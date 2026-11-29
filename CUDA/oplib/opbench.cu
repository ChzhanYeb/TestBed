// ============================================================================
//  oplib/opbench.cu  --  统一 Benchmark / 验证 主程序
//  ---------------------------------------------------------------------------
//  用法:
//     ./opbench [--csv out.csv] [--device-json dev.json] [--suite reduce,gemm,...]
//                [--warmup N] [--iters N] [--quick]
// ============================================================================
#include "common/test_harness.cuh"
#include "common/reference.h"
#include "reduce/test_reduce.cu"

#include <cstring>
#include <string>

using namespace oplib;

// 由各算子测试文件导出
#include "tests_todo.h"

int main(int argc, char** argv) {
    std::string csv_path = "results/opbench_results.csv";
    std::string dev_path = "results/device_info.json";
    std::string suite    = "reduce,gemm,softmax,online_softmax,flash_attention";
    bool quick = false;
    bool xcheck = false;
    std::vector<int> reduce_sizes;
    std::vector<int> gemm_sizes;
    std::vector<std::pair<int,int>> sm_shapes;      // softmax: (R, C)
    std::vector<int> osm_sizes;                     // online softmax: token 数
    std::vector<std::string> attn_cfgs;             // attention: "M,N,D[,causal]"

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--csv")          csv_path = next();
        else if (a == "--device-json") dev_path = next();
        else if (a == "--suite")   suite = next();
        else if (a == "--warmup")  cfg().warmup = std::stoi(next());
        else if (a == "--iters")   cfg().iters  = std::stoi(next());
        else if (a == "--quick")   quick = true;
        else if (a == "--debug")   cfg().debug = true;
        else if (a == "--xcheck")  xcheck = true;
        else if (a == "--bw")      cfg().achievable_bw_gbps = std::stod(next());
        else if (a == "--gemm-sizes") {
            std::string s = next();
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                gemm_sizes.push_back(std::stoi(s.substr(pos, c - pos)));
                pos = c + 1;
            }
        }
        else if (a == "--softmax-shapes") {
            std::string s = next();
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                const int R = std::stoi(s.substr(pos, c - pos));
                pos = c + 1;
                if (pos >= s.size()) break;
                c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                const int C = std::stoi(s.substr(pos, c - pos));
                pos = c + 1;
                sm_shapes.emplace_back(R, C);
            }
        }
        else if (a == "--osm-sizes") {
            std::string s = next();
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                osm_sizes.push_back(std::stoi(s.substr(pos, c - pos)));
                pos = c + 1;
            }
        }
        else if (a == "--attn") {
            std::string s = next();
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(';', pos);
                if (c == std::string::npos) c = s.size();
                attn_cfgs.push_back(s.substr(pos, c - pos));
                pos = c + 1;
            }
        }
        else if (a == "--reduce-sizes") {
            std::string s = next();
            size_t pos = 0;
            while (pos < s.size()) {
                size_t c = s.find(',', pos);
                if (c == std::string::npos) c = s.size();
                reduce_sizes.push_back(std::stoi(s.substr(pos, c - pos)));
                pos = c + 1;
            }
        }
        else { printf("unknown arg: %s\n", a.c_str()); return 1; }
    }

    if (quick) { cfg().warmup = 3; cfg().iters = 15; }
    // 实测可达带宽 (由 tools/bw_probe 标定): read-only 232 GB/s, r+w 225 GB/s
    if (cfg().achievable_bw_gbps <= 0.0) cfg().achievable_bw_gbps = 232.0;

    print_device_info();
    printf(" Config: warmup=%d  iters=%d  suites=%s\n", cfg().warmup, cfg().iters, suite.c_str());

    auto has = [&](const char* k) { return suite.find(k) != std::string::npos; };

    if (has("reduce")) {
        if (reduce_sizes.empty())
            reduce_sizes = quick ? std::vector<int>{(1 << 12), (1 << 20), (1 << 24)}
                                 : std::vector<int>{1 << 8, 1 << 12, 1 << 16, 1 << 20, 1 << 22, 1 << 24, 1 << 26};
        register_reduce_tests(reduce_sizes);
        if (xcheck) run_reduce_cross_check(reduce_sizes);
    }
    if (has("gemm")) {
        if (gemm_sizes.empty())
            gemm_sizes = quick ? std::vector<int>{1024}
                               : std::vector<int>{256, 512, 1024, 2048, 4096};
        register_gemm_tests(gemm_sizes);
    }
    if (has("softmax")) {
        if (sm_shapes.empty())
            sm_shapes = quick ? std::vector<std::pair<int,int>>{{8192, 1024}}
                              : std::vector<std::pair<int,int>>{{65536, 128}, {8192, 1024}, {512, 32768}, {4096, 2048}};
        register_softmax_tests(sm_shapes);
    }
    if (has("online_softmax")) {
        if (osm_sizes.empty())
            osm_sizes = quick ? std::vector<int>{8192}
                              : std::vector<int>{1024, 8192, 32768, 65536};
        register_online_softmax_tests(osm_sizes);
    }
    if (has("flash_attention")) {
        if (attn_cfgs.empty())
            attn_cfgs = quick ? std::vector<std::string>{"1024,1024,64"}
                              : std::vector<std::string>{"512,512,64", "1024,1024,64",
                                                         "2048,2048,64", "4096,4096,64",
                                                         "1024,1024,64,causal",
                                                         "2048,2048,128,causal"};
        register_flash_attention_tests(attn_cfgs);
    }

    if (registry().empty()) { printf("no test registered\n"); return 1; }

    L2Flusher flusher;

    // ---------------- 按算子分组执行 ----------------
    std::string cur_op;
    print_header();
    for (auto& p : registry()) {
        TestCase& tc = *p;
        if (tc.op != cur_op) {
            if (!cur_op.empty()) printf("\n");
            cur_op = tc.op;
        }
        run_one(tc, flusher);
        print_result(tc);
    }

    // ---------------- 汇总 ----------------
    int pass = 0, fail = 0;
    for (auto& p : registry()) (p->res.correct ? pass : fail)++;
    printf("\n================ SUMMARY: %d PASS / %d FAIL / %d total ================\n",
           pass, fail, (int)registry().size());
    if (fail) {
        printf(" FAILED CASES:\n");
        for (auto& p : registry())
            if (!p->res.correct)
                printf("   - %s | %s | %s | %s\n", p->op.c_str(), p->version.c_str(),
                       p->dtype.c_str(), p->shape.str().c_str());
    }

    dump_csv(csv_path.c_str());
    dump_device_json(dev_path.c_str());
    cleanup();
    return fail ? 1 : 0;
}