# Step 1 与 backup 参考实现的 5 条差异复盘

> 本笔记在 Step 1 已合入 `main`（PR #1）并按计划书 v3 补齐 EXIF、多分辨率/越界/无效框与相似字符单测后，只读对照 `backup` 分支（`audit_copilot/audit/ocr_locator.py` 与 `audit_copilot/audit/verifier.py`）整理。

1. **补齐 EXIF 方向归一化**：`backup` 的 `ocr_locator.py` 直接 `Image.open(...).convert("RGB")` 未做 EXIF 转正，遇手机带 Orientation 标签的旋转图会导致 OCR 像素框与前端展示错位；新版封装 `load_image_exif_normalized()` 统一执行 `ImageOps.exif_transpose()` 后再输入 OCR。
2. **无效/退化框显式拒收**：`backup` 只做坐标除法与简单边界截断，完全画外或零宽高框会静默流向下游；新版 `quad_to_norm_xyxy()` 对非法尺寸、空点集及裁剪后 `x2 <= x1` / `y2 <= y1` 的退化框显式抛 `ValueError`，并在 OCR 入口安全丢弃。
3. **易混字符分级替代一刀切布尔判定**：`backup` 的 `models_equal()` 只返回 `True/False`，遇到 OCR 低置信度将 `0` 错识为 `O` 会直接误杀判 `reject`；新版 `compare_model()` 实现四级比对（精确 → 归一化 → `O/0` 与 `I/1` 按置信度分流 → 其他驳回），并显式声明 `0.90` 为未校准经验初值（待 Step 3 在 `dev` 集校准）。
4. **纯函数解耦 OCR 引擎便于 CI 无图验证**：`backup` 的视觉分析紧耦合磁盘 PNG 与本地文件缓存 `ocr_cache_v2.json`；新版拆出纯函数 `audit_lines(lines, declared_model)`，使 GitHub Actions CI 不依赖任何 O2 原图即可快速回归全部正反契约。
5. **暂缓持久化 OCR 缓存以保持最小可读性**：`backup` 在底层直接维护全局 `_MEM_CACHE` 与磁盘 JSON 缓存；Step 1 先刻意保持无状态轻量单文件便于学习理解，待 Step 3 跑全量 64 条批量评测时再按需引入只读缓存层。
