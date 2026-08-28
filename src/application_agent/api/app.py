from fastapi import FastAPI

from application_agent.api.exception_handlers import register_exception_handlers
from application_agent.api.middleware import RequestContextMiddleware
from application_agent.api.routers.analyses import router as analyses_router
from application_agent.api.routers.health import router as health_router
from application_agent.api.routers.metrics import router as metrics_router
from application_agent.config import Settings
from application_agent.observability import configure_logging

settings = Settings()
configure_logging(level=settings.log_level, console=settings.log_console)

app = FastAPI(
    title="Application Agent API",
    version="0.1.0",
)

app.add_middleware(RequestContextMiddleware)

register_exception_handlers(app)

app.include_router(health_router)
app.include_router(metrics_router)
app.include_router(analyses_router)
