"""检索查询预处理：中文问题 → 追加英文领域词，让词面通路（BM25）能命中英文正文。

注意：扩展结果只用于精排的词面打分，不用于向量召回（实测拼进 embedding 会引入回归，
见 eval/reports/analysis.md）。只做“追加”不改写原问题。
"""
from __future__ import annotations

import re

# 中文术语 → FastAPI 文档中的英文说法（按长度降序匹配，避免“请求”吃掉“请求体”）
GLOSSARY: list[tuple[str, str]] = [
    ("请求体参数", "request body parameters"), ("嵌套模型", "nested models"), ("请求体", "request body"),
    ("查询参数", "query parameters"), ("路径参数", "path parameters"), ("表头参数", "header parameters"),
    ("请求头", "headers"), ("头部参数", "header parameters"), ("cookie参数", "cookie parameters"),
    ("后台任务", "background tasks"), ("静态文件", "static files"), ("状态码", "status code"),
    ("响应头", "response headers"), ("响应模型", "response model"), ("响应体", "response body"),
    ("错误处理", "handling errors"), ("依赖注入", "dependencies"), ("子依赖", "sub dependencies"),
    ("全局依赖", "global dependencies"), ("中间件", "middleware"), ("上传文件", "upload files"),
    ("表单字段", "form fields"), ("表单", "forms"), ("数据库", "database"),
    ("测试", "testing"), ("部署", "deployment"), ("多阶段构建", "multi stage build dockerfile"),
    ("认证", "authentication"), ("鉴权", "authorization"), ("校验", "validation"),
    ("元数据", "metadata"), ("模板", "templates"),
    ("流式", "streaming"), ("服务端推送", "server sent events"), ("依赖", "dependency"),
    ("路由", "router"), ("分页", "pagination"),
    ("限流", "rate limit"), ("缓存", "cache"), ("权限", "permissions"), ("角色", "roles"),
]
GLOSSARY.sort(key=lambda kv: -len(kv[0]))
_PATTERN = re.compile("|".join(re.escape(k) for k, _ in GLOSSARY))
_GLOSSARY_MAP = dict(GLOSSARY)


def expand_query(query: str) -> str:
    """返回 原问题 + 命中的英文术语（去重，保持出现顺序）。"""
    extra: list[str] = []
    for m in _PATTERN.finditer(query):
        en = _GLOSSARY_MAP[m.group(0)]
        if en not in extra:
            extra.append(en)
    return f"{query} {' '.join(extra)}".strip() if extra else query
