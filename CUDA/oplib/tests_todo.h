#pragma once
// ============================================================================
//  oplib/tests_todo.h
//  各算子测试用例的集中注册入口 (由 opbench 的 --suite 参数选择)
// ============================================================================
#include <vector>
#include "gemm/test_gemm.cu"
#include "softmax/test_softmax.cu"
#include "online_softmax/test_online_softmax.cu"
#include "flash_attention/test_flash_attention.cu"
