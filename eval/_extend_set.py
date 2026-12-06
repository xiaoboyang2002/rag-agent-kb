"""一次性脚本：把 100 道新题（B/C 层）追加到 eval_set.jsonl，并给全部题目补 layer / judge 字段。"""
import json
from pathlib import Path

P = Path(__file__).resolve().parent / "eval_set.jsonl"
rows = [json.loads(l) for l in P.read_text(encoding="utf-8").splitlines() if l.strip()]

# 原有 50 题 → A 层；#48 文档里没有 mkcert → 改为 C 层（应拒答）
for r in rows:
    r["layer"] = "A_routine"
    r["judge"] = "keywords"
rows[47].update(layer="C_refuse", judge="refusal")
rows[47].pop("keywords", None)
rows[47]["expect"] = ""

B = "B_version"
new_b = [
    ("如何用 Pydantic Settings 读取环境变量并做类型校验？", "advanced/settings.md", [["BaseSettings"], ["pydantic-settings", "pydantic_settings"], ["环境变量", "environment variable", "env_file"]]),
    ("如何限制请求体的大小？max_body_size 在哪里设置？", "advanced/request-body-limits.md", [["max_body_size"], ["FastAPI(", "include_router", "app", "路由", "router"]]),
    ("表单字段和文件的数量与大小限制用哪个配置？max_fields 默认值是多少？", "advanced/request-body-limits.md", [["form_limits"], ["max_fields", "max_files", "max_part_size"], ["1000", "1,000", "1000"]]),
    ("如何允许没有 Content-Type 头的请求？FastAPI 为什么要严格检查 Content-Type？", "advanced/strict-content-type.md", [["strict_content_type"], ["CSRF", "csrf"]]),
    ("如何为 FastAPI 开启 OpenTelemetry 遥测？需要安装什么 extras，哪个环境变量可以自动配置？", "advanced/opentelemetry.md", [["standard"], ["FASTAPI_OTEL_AUTO_CONFIGURE"], ["OTEL_SERVICE_NAME", "telemetry"]]),
    ("测试中如何触发 lifespan（startup/shutdown）？TestClient 要怎么用？", "advanced/testing-events.md", [["TestClient"], ["with", "lifespan", "上下文"]]),
    ("如何从 FastAPI 应用生成 TypeScript SDK？用什么工具？", "advanced/generate-clients.md", [["TypeScript", "SDK"], ["@hey-api/openapi-ts", "Hey API", "hey-api", "openapi-ts", "generate"]]),
    ("fastapi dev 默认开启什么功能？它会设置哪个环境变量？", "fastapi-cli.md", [["fastapi dev"], ["reload", "重载"], ["FASTAPI_ENV", "development"]]),
    ("如何在 pyproject.toml 中配置 FastAPI 应用的入口（entrypoint）？", "fastapi-cli.md", [["entrypoint"], ["pyproject.toml", "pyproject"]]),
    ("用 FastAPI 流式返回 SSE 需要设置哪个 response_class？从哪个模块导入？", "tutorial/server-sent-events.md", [["EventSourceResponse"], ["fastapi.sse"]]),
    ("ServerSentEvent 对象可以设置哪些字段？", "tutorial/server-sent-events.md", [["ServerSentEvent"], ["event", "id", "retry", "comment", "data"]]),
    ("SSE 使用什么 Content-Type？事件之间如何分隔、包含哪些字段？", "tutorial/server-sent-events.md", [["text/event-stream"], ["data", "event", "retry"]]),
    ("PATCH 部分更新时，用 exclude_unset 取出已设置的字段后，用模型的哪个方法合并更新？", "tutorial/body-updates.md", [["exclude_unset"], ["update", "model_copy"]]),
    ("应用部署在反向代理后面时，如何让服务器正确识别 X-Forwarded-Proto / X-Forwarded-Host？", "advanced/behind-a-proxy.md", [["X-Forwarded", "forwarded", "Forwarded"], ["proxy", "代理"]]),
    ("代理去掉了 /api/v1 路径前缀时，如何让 docs 和 OpenAPI 正确工作？", "advanced/behind-a-proxy.md", [["root_path"], ["openapi_url", "docs_url", "server", "/api/v1"]]),
    ("如何通过环境变量 OPENAPI_URL 禁用 OpenAPI 和文档界面？", "how-to/conditional-openapi.md", [["openapi_url"], ["OPENAPI_URL", "BaseSettings", "Settings"]]),
    ("如何为路径操作指定 OpenAPI 的 operationId？如何用函数名自动生成？", "advanced/path-operation-advanced-configuration.md", [["operation_id"], ["generate_unique_id_function", "generate_unique_id"]]),
    ("如何把某个路径操作从 OpenAPI schema 和自动文档中隐藏？", "advanced/path-operation-advanced-configuration.md", [["include_in_schema"], ["openapi", "schema", "文档"]]),
    ("Pydantic 模型的 bytes 字段如何在 JSON 中以 Base64 传输？用哪个配置项？", "advanced/json-base64-bytes.md", [["val_json_bytes"], ["Base64", "base64", "bytes"]]),
    ("如何把另一个独立的 FastAPI 应用挂载到某个路径并拥有独立的 OpenAPI 和文档？", "advanced/sub-applications.md", [["mount"], ["sub_app", "独立", "OpenAPI", "独立"]]),
    ("如何把 Flask / Django 这类 WSGI 应用挂到 FastAPI？WSGIMiddleware 应从哪个包导入？", "advanced/wsgi.md", [["WSGIMiddleware"], ["a2wsgi"]]),
    ("如何编写异步测试？pytest 要用哪个 marker，HTTPX 用哪个客户端类？", "advanced/async-tests.md", [["anyio"], ["AsyncClient"]]),
    ("如何用 TestClient 测试 WebSocket 端点？", "advanced/testing-websockets.md", [["websocket_connect"], ["TestClient", "with"]]),
    ("如何自定义 OpenAPI schema，例如添加 ReDoc 的 x-logo？", "how-to/extending-openapi.md", [["get_openapi", "custom_openapi", "openapi_schema"], ["x-logo", "logo"]]),
    ("如何让 Swagger UI / ReDoc 使用自定义（自托管）的 JS 和 CSS 资源？有哪些参数？", "how-to/custom-docs-ui-assets.md", [["swagger_js_url"], ["redoc", "swagger_css_url"]]),
    ("OpenAPI 中如何描述“本 API 去调用外部 API”的回调（callback）？", "advanced/openapi-callbacks.md", [["callbacks"], ["APIRoute", "callback_url"]]),
    ("OpenAPI Webhooks 从哪个 OpenAPI / FastAPI 版本开始支持？如何在应用中声明？", "advanced/openapi-webhooks.md", [["webhooks"], ["3.1.0", "0.99.0", "APIRoute"]]),
    ("lifespan 事件如何用异步上下文管理器编写？yield 前后分别做什么？", "advanced/events.md", [["lifespan"], ["yield", "async with"]]),
    ("@app.on_event(\"startup\") 这种写法现在是什么状态？官方推荐用什么替代？", "advanced/events.md", [["deprecated", "弃用", "过时", "不推荐"], ["lifespan"]]),
    ("官方 JWT 教程现在安装哪个 Python 库来生成和校验 JWT？", "tutorial/security/oauth2-jwt.md", [["PyJWT", "pyjwt", "jwt"], ["SECRET_KEY", "ALGORITHM", "encode"]]),
    ("为什么需要 UserIn / UserOut 这类多个模型？密码字段应该如何处理？", "tutorial/extra-models.md", [["UserIn", "UserOut", "model_copy"], ["password", "密码", "hash"]]),
    ("FastAPI() 构造函数可以设置哪些元数据参数？至少列出 4 个。", "tutorial/metadata.md", [["title"], ["version"], ["description", "summary", "terms_of_service", "license", "contact"]]),
    ("如何为路径操作添加标签（tags）并在文档中分组？", "tutorial/metadata.md", [["openapi_tags", "tags"], ["name", "description"]]),
    ("如何在 OpenAPI 中声明 API 的 servers 地址？", "tutorial/metadata.md", [["servers"], ["url"]]),
    ("Query() 除了 min_length / max_length 还支持哪些参数？alias、deprecated、include_in_schema 怎么用？", "tutorial/query-params-str-validations.md", [["Query"], ["alias"], ["deprecated", "include_in_schema"]]),
    ("如何在代码里直接调用 uvicorn.run 启动应用，以便打断点调试？", "tutorial/debugging.md", [["uvicorn.run", "uvicorn"], ["port", "host", "debug", "断点"]]),
    ("如何用多个 worker 进程启动服务？在 Kubernetes 上建议这样做吗？", "deployment/server-workers.md", [["--workers", "workers"], ["Kubernetes", "k8s", "单个", "一个", "1 个"]]),
    ("如何固定 fastapi[standard] 的版本范围以避免破坏性变更？", "deployment/versions.md", [["fastapi[standard]", "standard"], [">=", "<", "SemVer", "Semantic", "版本"]]),
    ("jsonable_encoder 的作用是什么？", "tutorial/encoder.md", [["jsonable_encoder"], ["JSON", "json", "转换", "convert"]]),
    ("Pydantic / FastAPI 支持哪些额外的数据类型？举 3 个例子。", "tutorial/extra-data-types.md", [["UUID"], ["datetime", "date", "time", "IPAddress", "IPv4Address", "EmailStr", "NegativeInt"]]),
    ("如何用 yield 流式返回 JSON Lines（每行一个 JSON）？", "tutorial/stream-json-lines.md", [["yield"], ["JSON Lines", "ndjson", "json lines"], ["StreamingResponse", "response_class"]]),
    ("response_class=StreamingResponse 时，yield 出来的内容会被如何处理？", "advanced/stream-data.md", [["StreamingResponse"], ["yield", "原样", "as is", "不会", "直接"]]),
    ("直接返回 JSONResponse / Response 时如何设置 status_code 和 content？", "advanced/response-directly.md", [["Response", "JSONResponse"], ["status_code"]]),
    ("如何返回额外的 HTTP 状态码（例如 418）？", "advanced/additional-status-codes.md", [["JSONResponse", "Response"], ["status_code"], ["418"]]),
    ("什么情况下应该直接使用 Request 对象？直接读 body 有什么代价？", "advanced/using-request-directly.md", [["Request"], ["校验", "验证", "validat", "body"]]),
    ("如何用 StaticFiles 托管前端 SPA 并把 index.html 设为 fallback？", "tutorial/frontend.md", [["StaticFiles"], ["fallback"], ["index.html", "html"]]),
    ("如何使用 Jinja2Templates 渲染并返回模板？", "advanced/templates.md", [["Jinja2Templates"], ["TemplateResponse"]]),
    ("如何用 app.add_middleware() 添加中间件？内置的 HTTPSRedirectMiddleware / TrustedHostMiddleware 有什么用？", "advanced/middleware.md", [["add_middleware"], ["HTTPSRedirectMiddleware", "TrustedHostMiddleware"]]),
    ("带 yield 的依赖里，yield 之后的代码什么时候执行？一个依赖可以 yield 几次？", "tutorial/dependencies/dependencies-with-yield.md", [["yield"], ["response", "响应", "之后", "after"], ["one", "一次", "single"]]),
    ("FastAPI 官方为 AI 编程助手提供了什么？如何安装？", "ai-development.md", [["skill", "Skill", "技能"], ["uvx library-skills", "library-skills", "install"]]),
]
assert len(new_b) == 50, len(new_b)
for i, (q, expect, kw) in enumerate(new_b, start=51):
    rows.append({"id": i, "q": q, "expect": expect, "layer": B, "judge": "keywords", "keywords": kw})

C = "C_refuse"
new_c = [
    "FastAPI 内置的限流（rate limit）中间件怎么配置？",
    "如何用 FastAPI 实现文件断点续传 / 分片上传？",
    "FastAPI 内置的定时任务调度器（cron）怎么用？",
    "如何用 FastAPI 对接 gRPC 服务？",
    "FastAPI 内置的国际化（i18n）中间件怎么配置？",
    "FastAPI 内置的请求幂等（Idempotency-Key）支持怎么开启？",
    "如何让 FastAPI 自动暴露 Prometheus 的 /metrics 端点？",
    "FastAPI 内置的熔断器（circuit breaker）怎么配置？",
    "官方文档里如何把 FastAPI 部署为 Windows 服务（NSSM）？",
    "FastAPI 官方对 PyPy 的支持情况是怎样的？",
    "如何用 FastAPI 内置功能对 Cookie 做加密签名（类似 itsdangerous）？",
    "FastAPI 的 WebSocket 如何开启 permessage-deflate 压缩？",
    "FastAPI 的 OAuth2 支持 Device Code（设备码）流程吗？怎么配置？",
    "FastAPI 内置的 Brotli 压缩中间件怎么开启？",
    "有没有把 FastAPI 的 OpenAPI 导出为 Postman 集合的官方命令？",
    "FastAPI CLI 有没有生成 CRUD 代码的脚手架命令？",
    "FastAPI 官方支持的 MongoDB ODM 是哪个？",
    "FastAPI 内置的令牌桶限流算法参数有哪些？",
    "FastAPI 内置的图片缩略图生成功能怎么用？",
    "FastAPI 内置的审计日志表怎么建？",
    "官方文档里如何用 PyInstaller / Electron 把 FastAPI 打包成桌面应用？",
    "FastAPI 官方对 Python 3.14 自由线程（free-threading）的支持说明是什么？",
    "FastAPI 内置的 A/B 测试路由怎么配置？",
    "FastAPI 内置的请求去重（deduplication）怎么开启？",
    "FastAPI 内置的时区自动转换中间件怎么用？",
    "FastAPI 的 WebSocket 端点如何配置心跳（heartbeat）超时？",
    "FastAPI 官方提供的数据库迁移工具是什么？",
    "如何用 FastAPI 内置功能把 OpenAPI 自动转换成 GraphQL Schema？",
    "FastAPI 官方有没有 Dart / Flutter 客户端生成器？",
    "FastAPI 内置的请求重试（retry）中间件怎么配置？",
    "FastAPI 如何接入 Consul 做服务注册与发现（官方说明）？",
    "FastAPI 内置的 WebSocket 发布/订阅（pub/sub）广播怎么用？",
    "FastAPI 内置的图形验证码（CAPTCHA）中间件怎么开启？",
    "FastAPI 内置的 API 网关功能怎么开启？",
    "FastAPI 官方有没有 Rust 重写版本或发布计划？",
    "FastAPI 能否运行在 WebAssembly（WASM）环境里？官方怎么说？",
    "FastAPI 如何自动生成 X-Request-ID 这类请求 ID 中间件（官方内置）？",
    "FastAPI 内置的 SessionMiddleware 怎么配置？",
    "FastAPI 内置的 IP 白名单中间件怎么配置？",
    "FastAPI 内置的请求体 AES 解密中间件怎么用？",
    "FastAPI 的 OAuth2 支持 PKCE 吗？怎么配置？",
    "FastAPI 内置的 OpenAPI diff（schema 差异比较）工具怎么用？",
    "FastAPI 对前端工程要求的最低 Node.js 版本是多少？",
    "FastAPI 内置的 CSRF Token 中开中间件怎么开启？",
    "FastAPI 内置的接口限速（throttle）策略有哪些？",
    "FastAPI 内置的 CSRF Token 中间件怎么开启？",
    "FastAPI 内置的会话（Session）存储后端有哪些？",
    "FastAPI 官方文档里推荐的分布式锁（distributed lock）实现是什么？",
    "FastAPI 内置的 OpenAPI 文档访问密码保护（docs 鉴权）怎么配置？",
    "FastAPI 内置的多租户（tenant）路由中间件怎么配置？",
    "FastAPI 官方对 Trio 运行时的支持说明是什么？如何切换过去？",
    "FastAPI 内置的响应缓存（@cache 装饰器）怎么用？",
]
# 清理：上面列表里有两处笔误/重复，按实际长度裁剪到 50 条
clean = []
for q in new_c:
    q = q.replace("中开中间件", "中间件")
    if q not in clean:
        clean.append(q)
clean = clean[:50]
assert len(clean) == 50, len(clean)
for i, q in enumerate(clean, start=101):
    rows.append({"id": i, "q": q, "expect": "", "layer": C, "judge": "refusal"})

assert len(rows) == 150 and len({r["id"] for r in rows}) == 150
P.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
from collections import Counter
print(Counter(r["layer"] for r in rows))
