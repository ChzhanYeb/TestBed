"""
    全局Fixture文件：所有测试文件可直接使用
"""

import pytest

# 会话级Fixture：整个测试过程只执行一次
@pytest.fixture(scope="session")
def init_db_session():
    print("\n【全局前置】连接数据库（会话级）")
    db_conn = "全局数据库连接对象"
    yield db_conn
    print("\n【全局后置】关闭数据库连接（会话级）")

# 函数级Fixture：所有用例可使用的通用数据
@pytest.fixture
def common_data():
    return {
        "base_url" : "http://api.test.com",
        "timeout"  : 10
    }


# 测试接口用例：使用全局Fixture
def test_query_api(init_db_session, common_data):
    # 使用会话级Fixture的数据库连接
    print(f"数据库连接：{init_db_session}")
    # 使用通用数据Fixture
    print(f"接口基础URL：{common_data['base_url']}")
    assert common_data["timeout"] == 10

def test_query_api_2(init_db_session, common_data):
    print(f"\n【用例2】数据库连接：{init_db_session}")
    assert init_db_session == "全局数据库连接对象"