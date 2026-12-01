"""
    Pytest 识别测试算例规则如下：
        测试文件：默认收集名为 test_*.py 或 *_test.py 的文件。
        测试函数：收集文件内以 test_ 开头的函数。
        测试类：  收集以 Test 开头、且没有 __init__ 方法的类。
        类内方法：收集测试类内以 test_ 开头的方法。

    Pytest 执行测试指令如下：
        # 方式1：运行当前目录所有用例（显示详细结果）
        pytest -v

        # 方式2：指定文件运行（精准执行，推荐）
        pytest test_calculate.py -v -s

"""

def add(a,b):
    return a+b

def sub(a,b):
    return a-b

def test_add():
    # 步骤1：准备测试数据
    num1 = 10
    num2 = 20
    expected = 31
    
    # 步骤2：执行待测试函数
    actual = add(num1, num2)
    
    # 步骤3：断言结果是否符合预期（核心）
    assert actual == expected, f"加法计算错误！预期{expected}，实际{actual}"

# 测试类：组织多个相关测试方法
class TestCalculate:
    # 测试减法功能（正常场景）
    def test_sub_normal(self):
        actual = sub(50, 20)
        assert actual == 30, f"减法计算错误！预期30，实际{actual}"
    
    # 测试减法功能（边界场景：负数）
    def test_sub_negative(self):
        actual = sub(10, 30)
        assert actual == -20, f"负数减法错误！预期-20，实际{actual}"
    