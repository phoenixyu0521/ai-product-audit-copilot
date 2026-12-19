# Step 4a 与 backup 参考实现的 5 条差异复盘

> 本笔记在 `feat/step4a-backend-api-sqlite` 本地 46/46 测试通过及 `127.0.0.1:8000` 实时 `curl.exe` 联调验证后，只读对照 `backup` 分支（`audit_copilot/web/app.py` 与 `audit_copilot/web/db.py`）整理。

1. **从静态数据集回放升级为真实图片上传 API + 全套安全守卫**：`backup` 的 `app.py` 只在进程内 `RuntimeStore` 懒加载 64 条公开集图片，完全没有接收用户上传图片的入口；新版提供 `POST /api/audit`（`multipart/form-data`），通过 Pillow `verify()` 校验真实 PNG/JPEG/WEBP 格式（拒收伪造扩展名）、限制单文件 `<=10MB`、随机 UUID 落盘至 `data/uploads/`（7 天自动清理），并在 `GET /api/uploads/{filename}` 用正则严格阻断路径穿越。
2. **人工改判从覆盖式 `UPSERT` 升级为严格只追加（append-only）审计表**：`backup` 的 `human_reviews` 以 `audit_unit_id` 为主键执行 `ON CONFLICT DO UPDATE`，每次改判都会抹掉历史并缺少操作者/版本哈希；新版拆分 `audit_runs` 与 `human_overrides`（外键关联），每次改判仅追加写入并固化 `original_label`、`override_label`、`operator`、`reason`、`rule_version`、`rules_sha256`、`created_at`，绝不覆盖机器原始结论或回填计入机器指标。
3. **服务端白名单校验并固化规则版本指纹**：`backup` 在内存字典中切换 `v0_naive / v1_hybrid` 且不校验单次请求的规则版本哈希；新版每次请求均校验 `rule_id@rule_version` 是否存在于服务端 `rules.json` 白名单中，同时校验 `review_date` 公历合法性与 `package_longest_edge_mm > 0`，并把 `rules_sha256` 写入每次运行与改判记录保证可复现。
4. **默认库路径隔离与本机安全绑定**：`backup` 固定写入 `data/audit_copilot.db` 且混合了前端静态展示逻辑；新版默认使用 `data/audit_records.db`（支持 `AUDIT_DB_PATH` 覆盖，零冲突保留旧库），并在入口显式绑定 `127.0.0.1:8000`，同时把 `GET /api/preview/threshold` 设计为纯只读反事实预览接口（供 Step 4b 灰度滑块使用，绝不修改正式规则或写库）。
5. **通过工厂函数 `create_app` 解耦 CI 测试与本地原图**：`backup` 启动强耦合本地 O2 数据集路径，无法在 GitHub Actions 无图环境中做完整 API 测试；新版支持注入临时 `db_path`、`upload_dir` 与轻量 `scan_fn`，让上传守卫、版本隔离、只追加审计日志和路径穿越拦截全部在 CI 中无原图全量回归。
