import pytest

if __name__ == "__main__":
    # 场景1：执行冒烟用例 + 生成HTML报告
    pytest.main([
        "-vs",                      # 组合参数：-v 和 -s
        "-m", "smoke",              # 按标记执行测试用例
        "--html=smoke_report.html", # 生成HTML报告并指定文件名
        "--self-contained-html"     # 生成自包含的HTML报告
    ])

    # 场景2：执行指定文件 + 失败重试
    # pytest.main([
    #     "-vs",
    #     "tests/test_login.py",
    #     "--reruns=3"
    # ])

    # 场景3：执行所有用例并并行
    # pytest.main([
    #     "-vs",
    #     "-n", "auto"
    # ])
