"""工具注册表：清单校验、参数校验、分支权限、审计与写工具幂等。"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import ToolAudit


class ToolError(RuntimeError):
    """工具执行失败（业务错误，返回 ok=false）。"""

    code = "TOOL_ERROR"


class ToolNotFound(ToolError):
    code = "TOOL_NOT_FOUND"


class ToolForbidden(ToolError):
    code = "TOOL_FORBIDDEN"


class ToolValidationError(ToolError):
    code = "TOOL_VALIDATION_ERROR"


def _load_manifest() -> dict[str, Any]:
    path = get_settings().tool_manifest_path
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    tools = manifest.get("tools")
    if not isinstance(tools, list) or len(tools) != 8:
        raise ToolError(f"工具清单应包含 8 个工具，实际 {0 if not isinstance(tools, list) else len(tools)}")
    seen: set[str] = set()
    for item in tools:
        for key in ("name", "description", "usage", "notUsage", "paramsSchema"):
            if not item.get(key):
                raise ToolError(f"工具 {item.get('name')} 缺少字段 {key}")
        if item["name"] in seen:
            raise ToolError(f"工具名重复：{item['name']}")
        seen.add(item["name"])
    return manifest


@lru_cache(maxsize=1)
def get_manifest() -> dict[str, Any]:
    return _load_manifest()


def reset_manifest_cache() -> None:
    get_manifest.cache_clear()


def list_tools() -> list[dict[str, Any]]:
    """GET /tools 返回的结构（脱敏，不含内部实现）。"""
    out = []
    for tool in get_manifest()["tools"]:
        out.append(
            {
                "name": tool["name"],
                "description": tool["description"],
                "usage": tool["usage"],
                "notUsage": tool["notUsage"],
                "readOnly": bool(tool.get("readOnly", False)),
                "idempotent": bool(tool.get("idempotent", False)),
                "allowedBranches": list(tool.get("allowedBranches", [])),
                "requires": list(tool.get("requires", [])),
                "paramsSchema": tool["paramsSchema"],
            }
        )
    return out


def get_tool(name: str) -> dict[str, Any]:
    for tool in get_manifest()["tools"]:
        if tool["name"] == name:
            return tool
    raise ToolNotFound(f"工具不存在：{name}")


_JSON_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
}


def validate_params(name: str, params: dict[str, Any]) -> dict[str, Any]:
    """按清单里的 JSON Schema 做轻量校验（不引入 jsonschema 依赖）。"""
    tool = get_tool(name)
    schema = tool["paramsSchema"]
    params = dict(params or {})
    _validate_object(schema, params, path=name)
    return params


def _validate_object(schema: dict[str, Any], value: Any, path: str) -> None:
    if not isinstance(value, dict):
        raise ToolValidationError(f"{path} 参数必须是对象")
    props: dict[str, Any] = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in value:
            raise ToolValidationError(f"{path} 缺少必填参数 {key}")
    if schema.get("additionalProperties") is False:
        extra = set(value) - set(props)
        if extra:
            raise ToolValidationError(f"{path} 存在未声明参数：{sorted(extra)}")
    for key, sub in props.items():
        if key not in value or value[key] is None:
            continue
        _validate_value(sub, value[key], f"{path}.{key}")


def _validate_value(schema: dict[str, Any], value: Any, path: str) -> None:
    expected = schema.get("type")
    if expected:
        py_type = _JSON_TYPES.get(expected)
        if py_type is None:
            raise ToolValidationError(f"{path} 声明了不支持的类型 {expected}")
        # bool 是 int 的子类，单独排除
        if expected in ("number", "integer") and isinstance(value, bool):
            raise ToolValidationError(f"{path} 应为数字，实际是布尔值")
        if expected == "integer":
            if not isinstance(value, int) or isinstance(value, bool):
                raise ToolValidationError(f"{path} 应为整数")
        elif not isinstance(value, py_type):
            raise ToolValidationError(f"{path} 应为 {expected}，实际是 {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"{path} 取值必须是 {schema['enum']} 之一")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolValidationError(f"{path} 不能小于 {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolValidationError(f"{path} 不能大于 {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise ToolValidationError(f"{path} 长度不能小于 {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ToolValidationError(f"{path} 长度不能大于 {schema['maxLength']}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _validate_value(schema["items"], item, f"{path}[{i}]")


def params_digest(tool_name: str, params: dict[str, Any], event_id: str | None = None) -> str:
    canonical = json.dumps(
        {"tool": tool_name, "params": params, "eventId": event_id},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_branch(name: str, branch: str | None) -> None:
    """分支权限：越界抛 TOOL_FORBIDDEN。branch=None 表示对话直接调用（不校验）。"""
    if branch is None:
        return
    tool = get_tool(name)
    allowed = tool.get("allowedBranches") or []
    if branch not in allowed:
        raise ToolForbidden(
            f"工具 {name} 不允许在处置分支 {branch} 调用（允许：{'/'.join(allowed)} 或对话直接调用）"
        )


def call_tool(
    session: Session,
    name: str,
    params: dict[str, Any] | None,
    *,
    branch: str | None = None,
    event_id: str | None = None,
    actor: str = "system",
) -> dict[str, Any]:
    """统一调用入口：校验 -> 权限 -> 幂等查重 -> 执行 -> 审计。

    返回 {"ok": True, "data": {...}, "idempotentReuse": bool}；
    业务失败返回 {"ok": False, "error": {"code","message"}}；
    越界/参数错误抛 ToolForbidden / ToolValidationError。
    """
    from app.tools.impl import IMPLEMENTATIONS

    tool = get_tool(name)
    params = validate_params(name, params or {})
    check_branch(name, branch)

    digest = params_digest(name, params, event_id)
    if not tool.get("readOnly") and tool.get("idempotent"):
        existing = session.scalar(
            select(ToolAudit).where(
                ToolAudit.tool_name == name,
                ToolAudit.params_digest == digest,
                ToolAudit.result_ok.is_(True),
            )
        )
        if existing is not None:
            side = json.loads(existing.side_effect or "{}")
            return {
                "ok": True,
                "data": side.get("data", {}),
                "idempotentReuse": True,
                "auditId": existing.id,
                "tool": name,
            }

    fn = IMPLEMENTATIONS.get(name)
    if fn is None:
        raise ToolNotFound(f"工具 {name} 未实现")

    audit = ToolAudit(
        tool_name=name,
        params_json=json.dumps(params, ensure_ascii=False, default=str),
        params_digest=digest,
        branch=branch,
        event_id=event_id,
        actor=actor,
        result_ok=False,
    )
    session.add(audit)
    try:
        data = fn(session, params, {"branch": branch, "event_id": event_id, "actor": actor})
        audit.result_ok = True
        audit.result_json = json.dumps(data, ensure_ascii=False, default=str)
        if not tool.get("readOnly"):
            audit.side_effect = json.dumps({"data": data}, ensure_ascii=False, default=str)
        session.commit()
        return {"ok": True, "data": data, "idempotentReuse": False, "auditId": audit.id, "tool": name}
    except ToolError as exc:
        audit.result_ok = False
        audit.result_json = json.dumps({"code": exc.code, "message": str(exc)}, ensure_ascii=False)
        session.commit()
        return {"ok": False, "error": {"code": exc.code, "message": str(exc)}, "tool": name}
    except Exception as exc:  # noqa: BLE001 - 工具失败不能拖垮事件链路
        audit.result_ok = False
        audit.result_json = json.dumps({"code": "TOOL_ERROR", "message": str(exc)}, ensure_ascii=False)
        session.commit()
        return {
            "ok": False,
            "error": {"code": "TOOL_ERROR", "message": f"工具 {name} 执行失败：{exc}"},
            "tool": name,
        }


def tool_audit_count(session: Session, tool_name: str | None = None) -> int:
    stmt = select(ToolAudit.id)
    if tool_name:
        stmt = stmt.where(ToolAudit.tool_name == tool_name)
    return len(session.scalars(stmt).all())
