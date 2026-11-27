"""钉的 torch 版本：运行期在加载 C++ 扩展之前先核它（``_register``）。

扩展自己也核一遍（``PyInit__C``），但那时共享库已经加载、Hooks 等已经在静态初始化里登记了；所以 Python 一侧
要先核，不符就不加载。这个值与 ``cmake/pins.cmake``、``pyproject.toml`` 里的钉是同一个，
``tests/test_build_pins.py`` 逐项对账。
"""

TORCH = "2.13.0"
