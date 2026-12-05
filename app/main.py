"""FastAPI 应用入口：建表、后台调度、事件总线、统一错误响应。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import router
from app.config import get_settings
from app.db import init_db
from app.services.event_service import EventConflictError, EventNotFoundError
from app.services.report_service import ReportNotFoundError
from app.services.scheduler import start_scheduler, stop_scheduler
from app.tools.llm_router import LLMError
from app.tools.registry import ToolError, ToolForbidden, ToolNotFound, ToolValidationError

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("fatigue")

STATUS_CODES = {
    400: "BAD_REQUEST",
    403: "TOOL_FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    503: "LLM_ERROR",
}


def error_response(status: int, code: str, message: str, details: list | None = None) -> JSONResponse:
    body: dict = {"error": {"code": code, "message": message}}
    if details:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("数据库就绪：%s", settings.database_url)
    if settings.scheduler_enabled:
        start_scheduler()
        logger.info("后台调度已启动（超时扫描 %.1fs）", settings.scheduler_interval_seconds)
    yield
    stop_scheduler()
    logger.info("应用已停止")


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="特征 → 事件 → 判级 → LangGraph 双图处置 → 报告 → 问答 的疲劳风险处置闭环 Agent（纯 Python 重建）",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    details = [
        {
            "field": ".".join(str(part) for part in error.get("loc", ())),
            "message": error.get("msg", "参数不合法"),
            "type": error.get("type", "value_error"),
        }
        for error in exc.errors()
    ]
    return error_response(422, "VALIDATION_ERROR", "请求参数校验失败", details)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = STATUS_CODES.get(exc.status_code, "HTTP_ERROR")
    message = str(exc.detail) if exc.detail else code
    return error_response(exc.status_code, code, message)


@app.exception_handler(EventNotFoundError)
async def event_not_found_handler(_: Request, exc: EventNotFoundError) -> JSONResponse:
    return error_response(404, "NOT_FOUND", str(exc))


@app.exception_handler(ReportNotFoundError)
async def report_not_found_handler(_: Request, exc: ReportNotFoundError) -> JSONResponse:
    return error_response(404, "NOT_FOUND", str(exc))


@app.exception_handler(EventConflictError)
async def conflict_handler(_: Request, exc: EventConflictError) -> JSONResponse:
    return error_response(409, "CONFLICT", str(exc))


@app.exception_handler(ToolForbidden)
async def tool_forbidden_handler(_: Request, exc: ToolForbidden) -> JSONResponse:
    return error_response(403, "TOOL_FORBIDDEN", str(exc))


@app.exception_handler(ToolNotFound)
async def tool_not_found_handler(_: Request, exc: ToolNotFound) -> JSONResponse:
    return error_response(404, "NOT_FOUND", str(exc))


@app.exception_handler(ToolValidationError)
async def tool_validation_handler(_: Request, exc: ToolValidationError) -> JSONResponse:
    return error_response(400, "TOOL_VALIDATION_ERROR", str(exc))


@app.exception_handler(ToolError)
async def tool_error_handler(_: Request, exc: ToolError) -> JSONResponse:
    return error_response(400, "TOOL_ERROR", str(exc))


@app.exception_handler(LLMError)
async def llm_error_handler(_: Request, exc: LLMError) -> JSONResponse:
    return error_response(503, "LLM_ERROR", f"大模型调用失败：{exc}")


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("未处理异常：%s", exc)
    return error_response(500, "INTERNAL", "服务内部错误")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.app_port, reload=False)
