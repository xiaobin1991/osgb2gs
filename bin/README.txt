这个 bin/ 文件夹是可选的：OSGB 默认由纯 Python 解析器读取，不需要 osgconv。

可选放入：
- splat-transform.exe：把 @playcanvas/splat-transform 打包成独立 exe 后放这里，
  .sog 转换就不需要用户装 Node（构建方式见 README 的评估，未实机验证）。
- osgconv.exe 及其依赖 DLL / OSG 插件：只有使用 osgconv 回退后端时才需要。
