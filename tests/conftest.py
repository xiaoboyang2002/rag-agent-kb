"""测试统一夹具：让单测不受本地 .env 影响。

.env 里 HYBRID_RECALL=true 是线上默认值；单测里的 FakeStore 没有 collection，
所以默认按关闭处理，需要测混合召回的用例自己显式传 hybrid_recall=True。
"""
from __future__ import annotations

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _isolate_settings():
    saved = settings.hybrid_recall
    settings.hybrid_recall = False
    yield
    settings.hybrid_recall = saved
