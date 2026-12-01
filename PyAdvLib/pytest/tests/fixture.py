"""
    Fixture基础示例：函数级前后置
"""
import pytest
from test_login import login

# 定义Fixture（默认scope="function"，每个用例执行前/后运行）
@pytest.fixture
def init_login_data():
    print("\n【前置操作】初始化登录测试数据：生成随机账号密码")

    # 1. 测试前：准备数据
    test_data = {
        "username" : "admin",
        "password" : "123456",
        "expected_code" : 200
    }

    # 2. 把数据交给测试用例，然后暂停
    yield test_data

    # 3. 测试结束后：执行清理
    print("\n【后置操作】清理登录测试数据：删除临时账号")

# 类级 Fixture：每个测试类只执行一次前后置
@pytest.fixture(scope="class")
def init_db_class():
    print("\n【类前置】连接数据库（类级）")
    db_conn = "数据库连接对象"
    yield db_conn
    print("\n【类后置】关闭数据库连接（类级）")

# 测试类：使用类级 Fixture
class TestUser:
    # 第一个用例：执行类前置
    def test_query_user(self, init_db_class):
        print("查询用户信息")
        assert init_db_class == "数据库连接对象"

     # 第二个用例：不执行类前置（复用连接）
    def test_update_user(self, init_db_class):
        print("更新用户信息")
        assert init_db_class == "数据库连接对象"


# 使用Fixture：直接将Fixture名作为参数传入用例
def test_login_with_fixture(init_login_data):
    # 调用Fixture返回的测试数据
    username = init_login_data["username"]
    password = init_login_data["password"]
    expected_code = init_login_data["expected_code"]

    # 执行登录函数（复用之前的 login 函数）
    result = login(username, password)

    assert result["code"] == expected_code, "登录失败"