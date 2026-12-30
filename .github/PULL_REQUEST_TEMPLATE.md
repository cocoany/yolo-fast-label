## 变更说明

<!-- 这个 PR 解决什么问题？做了什么？关联的 Issue（如有）： -->

## 变更类型

- [ ] Bug 修复
- [ ] 新功能
- [ ] 文档 / 教程
- [ ] 重构或性能改进
- [ ] 测试 / CI / 发布材料

## 验证

<!-- 写出实际运行过的检查、手工验证的场景和结果，不要只写“已测试”。 -->

- [ ] `node --check studio_web\app.js`
- [ ] `python -m compileall -q studio`
- [ ] `python -m py_compile run_studio.py launch_studio.py`
- [ ] 在隔离 `STUDIO_DATA_DIR` 下手工验证受影响的流程

## 数据与隐私检查

- [ ] 没有提交 `*.pt` / `*.pth` / `*.onnx`、`studio_data/`、`training/`、导出结果、日志或测试数据
- [ ] 没有提交 API Key、Token、`model_search_config.json`、个人路径、内网地址或真实图片
- [ ] 截图使用合成演示数据或已完成脱敏
- [ ] 新增网络请求不默认上传用户图片、标注或训练数据

## 许可证与文档

- [ ] 新依赖 / 新资产已确认许可证兼容，并更新 `THIRD_PARTY_NOTICES.md`
- [ ] 用户可见行为变化已同步更新 `README.md`、`HANDOFF.md`、`docs/OPERATION_GUIDE.md` 或界面内置教程
- [ ] 版本号 / 前端 `?v=` 参数已按需要同步
- [ ] 提交的贡献按 AGPL-3.0-or-later 提供，且我有权提交

