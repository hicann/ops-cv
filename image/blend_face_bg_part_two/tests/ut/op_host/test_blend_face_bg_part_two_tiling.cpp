/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_blend_face_bg_part_two_tiling.cpp
 * \brief BlendFaceBgPartTwo arch35 host Tiling UT（覆盖 FP32 + UINT8 分支）。
 *
 * 覆盖点：
 *   - blockFormer 512 元素对齐 + 每核 >= 4KB 多核切分逻辑；
 *   - ubFormer 256B（64 fp32 元素）对齐 UB 分块；
 *   - 首/尾 block 循环次数与尾块大小（含单 block「首==尾」、多 block 首尾不同、非对齐尾块）；
 *   - TilingKey 恒为双缓冲 BUFFER_MODE=1（无单缓冲下发路径；空 Tensor 走 blockDim=1 空跑，TilingKey 仍为双缓冲）；
 *   - 空 Tensor 支持（任一维=0 且四输入 origin shape 一致）：显式全维零扫描判空，blockDim=1、tiling 清零（epsilon
 * 透传）、输出同 shape 空 Tensor；
 *   - **bg_img dtype 分支**（DT_UINT8 → bufferDivisor=34 vs DT_FLOAT → bufferDivisor=40）；
 *   - epsilon 属性透传（负值/NaN 不做值域拦截）；workspace slot（0）声明；
 *   - 校验：四输入 dtype 非法拒绝、四输入 origin rank≠3 拒绝（rank0/rank2/rank4）、
 *     四输入 origin shape 不一致拒绝（含空 shape 不一致）、负维拒绝、非空 shape 乘积溢出拒绝。
 *
 * 说明：核数由 tiling 运行时 GetCoreNumAiv 决定，故不硬编码 coreNum/blockFormer 绝对值，
 * 而是以 tiling 代码承诺的数学关系做字段级断言（对齐 / CeilDiv / 首尾块重建 dim0），
 * 这样在不同平台 faker 核数下仍稳定，同时精确验证首尾块计算逻辑。
 */

#include <cmath>
#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/arch35/blend_face_bg_part_two_tiling_data.h"

namespace BlendFaceBgPartTwoUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "BlendFaceBgPartTwo";

// 切分常量（须与 op_host/arch35/blend_face_bg_part_two_tiling.cpp 保持一致）
static constexpr int64_t ELEM_ALIGN_FACTOR = 512;   // blockFormer 元素对齐因子
static constexpr int64_t FP32_ALIGN_ELEM = 256 / 4; // ubFormer 对齐（256B → 64 fp32 元素）
// TilingKey 编码取 ASCENDC_TPL 声明列表下标：BUFFER_MODE 列表仅 {1}，值 1 的下标为 0。
static constexpr uint64_t KEY_DOUBLE_BUFFER = 0UL; // 恒双缓冲

static inline int64_t CeilDiv(int64_t a, int64_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }

// 与 tiling 侧 TilingParse 的 CompileInfo 类型对应（空结构体即可，Build 需非空指针）
struct BlendFaceBgPartTwoCompileInfo {
} g_compileInfo;

// 构造四输入同 shape（前 3 输入 fp32 + bg_img 可变 dtype）+ 输出 fp32 + epsilon 属性的 tiling 上下文
static gert::TilingContextPara MakePara(const std::initializer_list<int64_t>& shape, float epsilon, uint64_t coreNum,
                                        uint64_t ubSize, ge::DataType bgImgDtype = ge::DT_FLOAT)
{
    gert::StorageShape s = {shape, shape};
    std::vector<gert::TilingContextPara::TensorDescription> inputs(
        {{s, ge::DT_FLOAT, ge::FORMAT_ND},
         {s, ge::DT_FLOAT, ge::FORMAT_ND},
         {s, ge::DT_FLOAT, ge::FORMAT_ND},
         {s, bgImgDtype, ge::FORMAT_ND}}); // bg_img dtype 可变（DT_FLOAT / DT_UINT8）
    std::vector<gert::TilingContextPara::TensorDescription> outputs({{s, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs({{"epsilon", Ops::Cv::AnyValue::CreateFrom<float>(epsilon)}});
    return gert::TilingContextPara(OP_NAME, inputs, outputs, attrs, &g_compileInfo, "Ascend950", coreNum, ubSize, 4096);
}

// 构造四输入各自 shape/dtype（StorageShape 同时指定 origin/storage）+ 输出 fp32 + epsilon 属性的 tiling 上下文。
// tiling 校验读取四输入 origin shape（rank=3 与逐维一致性），storage 可与 origin 不同以验证 origin 校验生效。
static gert::TilingContextPara MakeParaCustom(const std::vector<gert::StorageShape>& inShapes,
                                              const std::vector<ge::DataType>& inDtypes,
                                              const gert::StorageShape& outShape, float epsilon = 1.0e-12f)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    inputs.reserve(inShapes.size());
    for (size_t i = 0; i < inShapes.size(); ++i) {
        inputs.push_back({inShapes[i], inDtypes[i], ge::FORMAT_ND});
    }
    std::vector<gert::TilingContextPara::TensorDescription> outputs({{outShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs({{"epsilon", Ops::Cv::AnyValue::CreateFrom<float>(epsilon)}});
    return gert::TilingContextPara(OP_NAME, inputs, outputs, attrs, &g_compileInfo, "Ascend950", 64, 262144, 4096);
}

// 运行 tiling 并把 raw tiling data 还原为结构体
static const BlendFaceBgPartTwoTilingData* AsTilingData(const TilingInfo& info)
{
    EXPECT_GE(info.tilingDataSize, sizeof(BlendFaceBgPartTwoTilingData));
    return reinterpret_cast<const BlendFaceBgPartTwoTilingData*>(info.tilingData.get());
}

// 对成功路径统一校验首/尾块计算的数学关系
static void CheckTilingInvariants(const BlendFaceBgPartTwoTilingData* t, int64_t expectDim0)
{
    ASSERT_NE(t, nullptr);
    // dim0
    EXPECT_EQ(t->dim0, expectDim0);
    // 核数 >= 1
    EXPECT_GE(t->coreNum, 1);
    // blockFormer 512 元素对齐且 > 0
    EXPECT_GT(t->blockFormer, 0);
    EXPECT_EQ(t->blockFormer % ELEM_ALIGN_FACTOR, 0);
    // blockNum = CeilDiv(dim0, blockFormer)
    EXPECT_EQ(t->blockNum, CeilDiv(expectDim0, t->blockFormer));
    // ubFormer 256B（64 fp32 元素）对齐且 > 0
    EXPECT_GT(t->ubFormer, 0);
    EXPECT_EQ(t->ubFormer % FP32_ALIGN_ELEM, 0);
    // 首 block：循环次数与尾块大小
    EXPECT_EQ(t->ubLoopOfFormerBlock, CeilDiv(t->blockFormer, t->ubFormer));
    int64_t expectUbTailFormer = t->blockFormer - (t->ubLoopOfFormerBlock - 1) * t->ubFormer;
    EXPECT_EQ(t->ubTailOfFormerBlock, expectUbTailFormer);
    EXPECT_GT(t->ubTailOfFormerBlock, 0);
    EXPECT_LE(t->ubTailOfFormerBlock, t->ubFormer);
    // 尾 block：blockTail = dim0 - (blockNum-1)*blockFormer
    int64_t blockTail = expectDim0 - (t->blockNum - 1) * t->blockFormer;
    EXPECT_GT(blockTail, 0);
    EXPECT_LE(blockTail, t->blockFormer);
    EXPECT_EQ(t->ubLoopOfTailBlock, CeilDiv(blockTail, t->ubFormer));
    int64_t expectUbTailTail = blockTail - (t->ubLoopOfTailBlock - 1) * t->ubFormer;
    EXPECT_EQ(t->ubTailOfTailBlock, expectUbTailTail);
    EXPECT_GT(t->ubTailOfTailBlock, 0);
    EXPECT_LE(t->ubTailOfTailBlock, t->ubFormer);
    // 用首/尾块重建 dim0，验证切分自洽
    int64_t rebuilt = (t->blockNum - 1) * t->blockFormer + blockTail;
    EXPECT_EQ(rebuilt, expectDim0);
}

// 空 tensor 成功路径统一断言：blockDim=1、TilingKey 双缓冲、tiling 数据清零（epsilon 透传）、workspace slot 1 个 0
static void CheckEmptyTiling(const TilingInfo& info, float expectEpsilon)
{
    EXPECT_EQ(info.blockNum, 1u);
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    ASSERT_NE(t, nullptr);
    EXPECT_EQ(t->dim0, 0);
    EXPECT_EQ(t->coreNum, 0);
    EXPECT_EQ(t->blockFormer, 0);
    EXPECT_EQ(t->blockNum, 0);
    EXPECT_EQ(t->ubFormer, 0);
    EXPECT_EQ(t->ubLoopOfFormerBlock, 0);
    EXPECT_EQ(t->ubTailOfFormerBlock, 0);
    EXPECT_EQ(t->ubLoopOfTailBlock, 0);
    EXPECT_EQ(t->ubTailOfTailBlock, 0);
    EXPECT_FLOAT_EQ(t->epsilon, expectEpsilon);
    ASSERT_EQ(info.workspaceSizes.size(), 1u);
    EXPECT_EQ(info.workspaceSizes[0], 0u);
}

class BlendFaceBgPartTwoTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BlendFaceBgPartTwoTiling SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "BlendFaceBgPartTwoTiling TearDown." << std::endl; }
};

// case 1：小 shape 单 block（首块==尾块），验证基础切分 + 双缓冲 TilingKey + epsilon 透传
TEST_F(BlendFaceBgPartTwoTiling, tiling_single_block_small_shape)
{
    auto para = MakePara({4, 4, 3}, 1.0e-12f, 64, 262144); // dim0 = 48
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 48);
    // 数据量很小 → 单 block（首块与尾块为同一 block）
    EXPECT_EQ(t->blockNum, 1);
    EXPECT_FLOAT_EQ(t->epsilon, 1.0e-12f);
    // 单 block 场景：blockFormer 被 512 对齐上取整（512 > dim0=48），
    // 故首块统计按 blockFormer(512) 计算，尾块按真实 blockTail(48) 计算，二者不必相等。
    // 尾块（唯一实际 block）的元素数应等于 dim0。
    int64_t blockTail = t->dim0 - (t->blockNum - 1) * t->blockFormer;
    EXPECT_EQ(blockTail, 48);
    EXPECT_EQ(t->ubTailOfTailBlock, 48);
}

// case 1b：epsilon 为负 → 不校验值域，正常切分并透传 epsilon
TEST_F(BlendFaceBgPartTwoTiling, tiling_epsilon_negative_success)
{
    auto para = MakePara({4, 4, 3}, -1.0f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 48);
    EXPECT_FLOAT_EQ(t->epsilon, -1.0f);
}

// case 1c：epsilon 为 NaN → 不校验值域，正常切分并透传 NaN
TEST_F(BlendFaceBgPartTwoTiling, tiling_epsilon_nan_success)
{
    auto para = MakePara({4, 4, 3}, std::numeric_limits<float>::quiet_NaN(), 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 48);
    EXPECT_TRUE(std::isnan(t->epsilon));
}

// case 2：大 shape 多 block，dim0 = 512*multiple 且整除 → 尾块为满 block，验证多核首尾块一致
TEST_F(BlendFaceBgPartTwoTiling, tiling_multi_block_aligned)
{
    // dim0 = 512 * 40 = 20480，跨多核；每核 >=4KB 切分生效
    auto para = MakePara({160, 128, 1}, 5.0e-5f, 64, 262144); // dim0 = 20480
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 20480);
    EXPECT_FLOAT_EQ(t->epsilon, 5.0e-5f);
    // blockDim（框架 blockNum）应等于 tiling 结构体 blockNum
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), t->blockNum);
}

// case 3：非 512 对齐 dim0 → 尾块非满，验证尾块尺寸计算（首块与尾块循环/尾数可能不同）
TEST_F(BlendFaceBgPartTwoTiling, tiling_multi_block_unaligned_tail)
{
    // dim0 = 33333（非 512 对齐，且足够大触发多核）
    auto para = MakePara({33333, 1, 1}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 33333);
    // 尾块严格小于满 block（非对齐场景）
    int64_t blockTail = t->dim0 - (t->blockNum - 1) * t->blockFormer;
    EXPECT_LT(blockTail, t->blockFormer);
}

// case 4：ubFormer 分块循环触发（小 UB → 每 block 需多次 UB 循环），验证 UB 切分与首块尾块
TEST_F(BlendFaceBgPartTwoTiling, tiling_ub_multi_loop_small_ub)
{
    // ubSize 调小，使 ubFormer < blockFormer，强制 ubLoopOfFormerBlock > 1
    // ubSize=8192 → maxElem = 8192/40 = 204 → ubFormer = FloorAlign(204,64)=192
    auto para = MakePara({8, 8, 64}, 1.0e-12f, 8, 8192); // dim0 = 4096
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 4096);
    EXPECT_EQ(t->ubFormer, 192);          // FloorAlign(8192/40, 64)
    EXPECT_GT(t->ubLoopOfFormerBlock, 1); // 需要多次 UB 循环
}

// case 5：空 Tensor（dim0=0）→ 支持：走空 tiling 短路（blockDim=1、tiling 清零、TilingKey 双缓冲）
TEST_F(BlendFaceBgPartTwoTiling, tiling_empty_tensor)
{
    auto para = MakePara({0, 4, 3}, 1.0e-12f, 64, 262144); // dim0 = 0
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckEmptyTiling(info, 1.0e-12f);
}

// case 6：workspace slot 声明为 0（即使无 workspace 也须声明 1 个 slot，值为 0）
TEST_F(BlendFaceBgPartTwoTiling, tiling_workspace_slot)
{
    auto para = MakePara({4, 4, 3}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    ASSERT_EQ(info.workspaceSizes.size(), 1u);
    EXPECT_EQ(info.workspaceSizes[0], 0u);
}

// ========== 迭代 2 新增：uint8 分支覆盖（补齐 TilingKey 选择 + bufferDivisor 分支） ==========

// case 7：bg_img=uint8 单 block，验证 TilingKey 选择（仍为 BUFFER_MODE，与 dtype 无关）+ bufferDivisor=34
TEST_F(BlendFaceBgPartTwoTiling, tiling_uint8_single_block)
{
    auto para = MakePara({4, 4, 3}, 1.0e-12f, 64, 262144, ge::DT_UINT8); // dim0 = 48, bg_img=uint8
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 48);
    EXPECT_EQ(t->blockNum, 1);
    EXPECT_FLOAT_EQ(t->epsilon, 1.0e-12f);
    // uint8 分支：bufferDivisor=34（vs fp32 的 40），相同 ubSize 下 ubFormer 应更大
    // ubFormer = FloorAlign(ubSize/34, 64) vs FloorAlign(ubSize/40, 64)
    // 262144/34=7710 → FloorAlign(7710,64)=7680 vs 262144/40=6553 → FloorAlign(6553,64)=6528
    EXPECT_EQ(t->ubFormer, 7680); // uint8 分支 ubFormer 更大（34 < 40）
}

// case 8：bg_img=uint8 多 block，验证 bufferDivisor=34 下的多核切分与 UB 分块
TEST_F(BlendFaceBgPartTwoTiling, tiling_uint8_multi_block)
{
    // dim0 = 20480（足够大触发多核），bg_img=uint8
    auto para = MakePara({160, 128, 1}, 1.0e-12f, 64, 262144, ge::DT_UINT8);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 20480);
    // uint8 分支 minDtypeBits=8（vs fp32=32），相同 dim0 下核数计算受影响：
    // coreNum = min(CeilDiv(dim0 * minDtypeBits, 32768), availableCoreNum)
    // uint8: CeilDiv(20480*8, 32768) = CeilDiv(163840, 32768) = 5
    // fp32:  CeilDiv(20480*32, 32768) = CeilDiv(655360, 32768) = 20
    // 故 uint8 分支核数更少（数据量按 byte 计更小）
    EXPECT_GE(t->coreNum, 1);
    EXPECT_EQ(t->ubFormer, 7680); // uint8 分支 ubFormer（bufferDivisor=34）
}

// case 9：bg_img=uint8 小 UB 多次循环，验证 bufferDivisor=34 下 UB 切分
TEST_F(BlendFaceBgPartTwoTiling, tiling_uint8_ub_multi_loop_small_ub)
{
    // ubSize=8192 较小，强制多次 UB 循环
    // uint8: maxElem = 8192/34 = 241 → ubFormer = FloorAlign(241,64) = 192
    // fp32:  maxElem = 8192/40 = 204 → ubFormer = FloorAlign(204,64) = 192（相同结果，因对齐）
    auto para = MakePara({8, 8, 64}, 1.0e-12f, 8, 8192, ge::DT_UINT8); // dim0 = 4096
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 4096);
    EXPECT_EQ(t->ubFormer, 192);          // 与 fp32 巧合相同（256B 对齐约束主导）
    EXPECT_GT(t->ubLoopOfFormerBlock, 1); // 需要多次 UB 循环
}

// case 10：bg_img=uint8 空 Tensor，验证 KEY_UINT8 分支同样支持空 tiling 短路
TEST_F(BlendFaceBgPartTwoTiling, tiling_uint8_empty_tensor)
{
    auto para = MakePara({0, 4, 3}, 1.0e-12f, 64, 262144, ge::DT_UINT8); // dim0 = 0
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckEmptyTiling(info, 1.0e-12f);
}

// case 11：bg_img=uint8 非对齐尾块，验证首/尾 block 计算与 bufferDivisor=34
TEST_F(BlendFaceBgPartTwoTiling, tiling_uint8_unaligned_tail)
{
    // dim0 = 33333（非 512 对齐），bg_img=uint8
    auto para = MakePara({33333, 1, 1}, 1.0e-12f, 64, 262144, ge::DT_UINT8);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(KEY_DOUBLE_BUFFER));
    const auto* t = AsTilingData(info);
    CheckTilingInvariants(t, 33333);
    // 尾块严格小于满 block
    int64_t blockTail = t->dim0 - (t->blockNum - 1) * t->blockFormer;
    EXPECT_LT(blockTail, t->blockFormer);
    EXPECT_EQ(t->ubFormer, 7680); // uint8 分支 ubFormer
}

// ========== T19.2 对抗性 corner 覆盖（tiling 边界/溢出/尾块 lane） ==========

// case 12：dim0=1 单元素最小 shape → 正常切分为单 block
TEST_F(BlendFaceBgPartTwoTiling, tiling_dim_one_success)
{
    auto para = MakePara({1, 1, 1}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* t = AsTilingData(info);
    EXPECT_EQ(t->dim0, 1);
    EXPECT_EQ(t->blockNum, 1);
    EXPECT_EQ(t->ubLoopOfTailBlock, 1);
    EXPECT_EQ(t->ubTailOfTailBlock, 1);
}

// case 13：空维不在首维（dim=1 为 0）→ 显式全维零扫描判空，走空 tensor 短路
TEST_F(BlendFaceBgPartTwoTiling, tiling_empty_non_first_dim_success)
{
    auto para = MakePara({4, 0, 3}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckEmptyTiling(info, 1.0e-12f);
}

// case 13b：空维在尾维（dim=2 为 0）→ 显式全维零扫描判空，走空 tensor 短路
TEST_F(BlendFaceBgPartTwoTiling, tiling_empty_last_dim_success)
{
    auto para = MakePara({4, 4, 0}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckEmptyTiling(info, 1.0e-12f);
}

// case 13c：空 tensor 且 epsilon 为负 → 空 tensor 短路成功，epsilon 透传（不做值域校验）
TEST_F(BlendFaceBgPartTwoTiling, tiling_empty_epsilon_negative_success)
{
    auto para = MakePara({0, 4, 3}, -1.0f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckEmptyTiling(info, -1.0f);
}

// case 13d：空 shape 且四输入 origin shape 不一致 → 0.3 一致性校验拒绝（含 acc_face 非空而其他输入含 0 维）
TEST_F(BlendFaceBgPartTwoTiling, tiling_empty_shape_mismatch_failed)
{
    gert::StorageShape face = {{0, 4, 3}, {0, 4, 3}};
    gert::StorageShape maskMismatch = {{0, 4, 4}, {0, 4, 3}};
    auto para = MakeParaCustom({face, maskMismatch, face, face}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));

    gert::StorageShape nonEmptyFace = {{5, 7, 5}, {5, 7, 5}};
    gert::StorageShape emptyMaxMask = {{0, 1, 1}, {0, 1, 1}};
    auto para2 = MakeParaCustom({nonEmptyFace, nonEmptyFace, emptyMaxMask, nonEmptyFace},
                                {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, nonEmptyFace);
    TilingInfo info2;
    EXPECT_FALSE(ExecuteTiling(para2, info2));
}

// case 14：动态占位 -1 未经框架解析（框架域外防御形态）→ tiling 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_negative_dim_rejected)
{
    auto para = MakePara({-1, 4, 3}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 15：dim0=INT64_MAX → CeilDiv/CeilAlign 溢出安全，blockFormer 对齐且 blockNum 重建自洽
TEST_F(BlendFaceBgPartTwoTiling, tiling_dim0_int64_max_no_overflow)
{
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    auto para = MakePara({kMax, 1, 1}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* t = AsTilingData(info);
    EXPECT_EQ(t->dim0, kMax);
    EXPECT_GT(t->blockFormer, 0);
    EXPECT_EQ(t->blockFormer % ELEM_ALIGN_FACTOR, 0);
    // 用除法形态重建 blockNum，避免测试侧 CeilDiv(a+b-1) 自身溢出
    int64_t expectBlockNum = kMax / t->blockFormer + (kMax % t->blockFormer != 0 ? 1 : 0);
    EXPECT_EQ(t->blockNum, expectBlockNum);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), expectBlockNum);
    int64_t blockTail = kMax - (t->blockNum - 1) * t->blockFormer;
    EXPECT_GT(blockTail, 0);
    EXPECT_LE(blockTail, t->blockFormer);
    EXPECT_GT(t->ubLoopOfTailBlock, 0);
    EXPECT_GT(t->ubTailOfTailBlock, 0);
}

// case 16：元素总数乘法溢出（无 0 维）→ 非空 shape 乘积溢出，tiling 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_shape_size_overflow_rejected)
{
    auto para = MakePara({std::numeric_limits<int64_t>::max() / 2 + 1, 2, 1}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 17：前缀乘法溢出且后继维为 0 → 任一维为 0 即空 tensor（显式全维零扫描），先于溢出/切分 → 空 tensor 成功
TEST_F(BlendFaceBgPartTwoTiling, tiling_prefix_overflow_trailing_zero_empty_success)
{
    auto para = MakePara({std::numeric_limits<int64_t>::max(), 2, 0}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    CheckEmptyTiling(info, 1.0e-12f);
}

// case 18：尾块 lane 数 = 1（ubFormer=192, blockTail=193）→ 末次 repeat 仅 1 lane
TEST_F(BlendFaceBgPartTwoTiling, tiling_ub_tail_one_lane)
{
    auto para = MakePara({193, 1, 1}, 1.0e-12f, 64, 8192);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* t = AsTilingData(info);
    EXPECT_EQ(t->ubFormer, 192);
    EXPECT_EQ(t->ubLoopOfTailBlock, 2);
    EXPECT_EQ(t->ubTailOfTailBlock, 1);
}

// case 19：尾块 lane 数 = ubFormer 整向量（64）→ 末次 repeat 满向量
TEST_F(BlendFaceBgPartTwoTiling, tiling_ub_tail_full_vector)
{
    auto para = MakePara({64, 1, 1}, 1.0e-12f, 64, 4224);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto* t = AsTilingData(info);
    EXPECT_EQ(t->ubFormer, 64);
    EXPECT_EQ(t->ubLoopOfTailBlock, 1);
    EXPECT_EQ(t->ubTailOfTailBlock, 64);
}

// ========== 下沉至 Tiling 的校验负向覆盖（rank=3 / origin shape 一致性 / dtype） ==========

// case 20：acc_face rank=2 → tiling rank=3 校验拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_acc_face_rank2_failed)
{
    gert::StorageShape face = {{4, 4}, {4, 4}};
    gert::StorageShape normal = {{4, 4, 3}, {4, 4, 3}};
    auto para = MakeParaCustom({face, normal, normal, normal}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, normal);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 20b：四输入 rank=2（{2,8}）→ rank=3 校验拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_rank2_failed)
{
    auto para = MakePara({2, 8}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 20c：四输入 rank=4（{2,2,4,3}）→ rank=3 校验拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_rank4_failed)
{
    auto para = MakePara({2, 2, 4, 3}, 1.0e-12f, 64, 262144);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 20d：四输入 rank=0 标量 → rank=3 校验拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_rank0_scalar_failed)
{
    gert::StorageShape scalar = {{}, {}};
    auto para = MakeParaCustom({scalar, scalar, scalar, scalar}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, scalar);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 21：acc_mask origin rank 与 acc_face 不一致（storage 已归一化为 acc_face shape）→ 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_acc_mask_rank_mismatch_failed)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    gert::StorageShape maskMismatch = {{4, 4}, {4, 4, 3}};
    auto para = MakeParaCustom({face, maskMismatch, face, face}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 21b：max_mask origin rank 与 acc_face 不一致 → 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_max_mask_rank_mismatch_failed)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    gert::StorageShape maxMaskMismatch = {{4, 4}, {4, 4, 3}};
    auto para = MakeParaCustom({face, face, maxMaskMismatch, face}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 21c：bg_img origin rank 与 acc_face 不一致（rank=4）→ 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_bg_img_rank_mismatch_failed)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    gert::StorageShape bgImgMismatch = {{2, 2, 4, 3}, {4, 4, 3}};
    auto para = MakeParaCustom({face, face, face, bgImgMismatch}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 22：max_mask 逐维 origin shape 与 acc_face 不一致（storage 已归一化）→ 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_max_mask_dim_mismatch_failed)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    gert::StorageShape maxMaskMismatch = {{4, 5, 3}, {4, 4, 3}};
    auto para = MakeParaCustom({face, face, maxMaskMismatch, face}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 23：bg_img 逐维 origin shape 与 acc_face 不一致（storage 已归一化）→ 拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_bg_img_dim_mismatch_failed)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    gert::StorageShape bgImgMismatch = {{4, 4, 4}, {4, 4, 3}};
    auto para = MakeParaCustom({face, face, face, bgImgMismatch}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// case 24：acc_mask dtype 非 FLOAT（DT_BF16 / DT_INT32）→ dtype 校验拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_acc_mask_dtype_invalid)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    for (DataType maskDtype : {DT_BF16, DT_INT32}) {
        auto para = MakeParaCustom({face, face, face, face}, {DT_FLOAT, maskDtype, DT_FLOAT, DT_FLOAT}, face);
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(para, info)) << "acc_mask dtype=" << static_cast<int>(maskDtype);
    }
}

// case 25：bg_img dtype 非法（DT_INT32，非 FLOAT/UINT8）→ dtype 校验拒绝
TEST_F(BlendFaceBgPartTwoTiling, tiling_bg_img_dtype_invalid)
{
    gert::StorageShape face = {{4, 4, 3}, {4, 4, 3}};
    auto para = MakeParaCustom({face, face, face, face}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT32}, face);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

} // namespace BlendFaceBgPartTwoUT
