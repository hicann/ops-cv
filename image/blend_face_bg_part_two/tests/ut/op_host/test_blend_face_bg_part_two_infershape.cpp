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
 * \file test_blend_face_bg_part_two_infershape.cpp
 * \brief BlendFaceBgPartTwo InferShape UT（KEY_FP32 核心路径）。
 *
 * 覆盖点：
 *   - InferShape：不校验 rank/四输入 shape 一致性，任意 rank（含 rank=0 标量/rank=2/rank=3/rank=4）、
 *     四输入 shape 不一致、空 tensor 与 unknown rank（-2）均原样透传 acc_face shape；
 *   - VerifyFunc（include graph_infer.cpp 直调）：校验四输入 dtype 与四输入 rank=3
 *     （unknown-rank 单元素 [-2] 豁免），不校验 shape 一致性与 epsilon。
 *
 * 四输入（acc_face/acc_mask/max_mask/bg_img）均 fp32。
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "../../../op_graph/blend_face_bg_part_two_graph_infer.cpp"

namespace BlendFaceBgPartTwoUT {
using namespace std;

static const std::string OP_NAME = "BlendFaceBgPartTwo";

// 构造四输入同 shape + 一输出的 infershape 上下文
static gert::InfershapeContextPara MakePara(const gert::StorageShape& in, const gert::StorageShape& out)
{
    return gert::InfershapeContextPara(OP_NAME,
                                       {
                                           {in, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {in, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {in, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {in, ge::DT_FLOAT, ge::FORMAT_ND},
                                       },
                                       {
                                           {out, ge::DT_FLOAT, ge::FORMAT_ND},
                                       });
}

// 构造四输入各自 shape + 一输出的 infershape 上下文（用于四输入 shape 不同的用例）
static gert::InfershapeContextPara MakeParaCustom(const std::vector<gert::StorageShape>& ins)
{
    std::vector<gert::InfershapeContextPara::TensorDescription> inputs;
    inputs.reserve(ins.size());
    for (const auto& in : ins) {
        inputs.push_back({in, ge::DT_FLOAT, ge::FORMAT_ND});
    }
    gert::StorageShape out = {{}, {}};
    return gert::InfershapeContextPara(OP_NAME, inputs, {{out, ge::DT_FLOAT, ge::FORMAT_ND}});
}

class BlendFaceBgPartTwoInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BlendFaceBgPartTwoInfershape SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "BlendFaceBgPartTwoInfershape TearDown." << std::endl; }
};

// case 1：rank=3 正常路径 → 输出 shape = acc_face shape
TEST_F(BlendFaceBgPartTwoInfershape, infershape_rank3_success)
{
    auto para = MakePara({{4, 4, 3}, {4, 4, 3}}, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 4, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 2：rank=3 动态维 → 输出继承动态维
TEST_F(BlendFaceBgPartTwoInfershape, infershape_rank3_dynamic_success)
{
    auto para = MakePara({{-1, 128, 3}, {-1, 128, 3}}, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, 128, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 3：rank=2 → 输出继承 acc_face shape（rank 不做校验）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_rank2_success)
{
    auto para = MakePara({{2, 3}, {2, 3}}, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 4：rank=4 → 输出继承 acc_face shape（rank 不做校验）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_rank4_success)
{
    auto para = MakePara({{2, 4, 4, 3}, {2, 4, 4, 3}}, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 4, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 6：空 tensor（dim=0，rank=3）→ 透传：输出继承 acc_face 空 shape，SUCCESS（空 tensor 由 Tiling 支持）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_empty_tensor_passthrough)
{
    auto para = MakePara({{0, 4, 3}, {0, 4, 3}}, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{0, 4, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5：unknown rank（-2）透传 → 输出继承 unknown rank，成功
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_passthrough)
{
    auto para = MakePara({{-2}, {-2}}, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5a：acc_face unknown rank（-2）+ 其余 known → 输出透传 acc_face shape（[-2]）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_mixed_known_passthrough)
{
    auto para = MakeParaCustom({{{-2}, {-2}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5b：部分 known（acc_face/acc_mask/bg_img 为 -2、max_mask known）→ 输出透传 acc_face shape（[-2]）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_partial_known_passthrough)
{
    auto para = MakeParaCustom({{{-2}, {-2}}, {{-2}, {-2}}, {{8, 6, 5}, {8, 6, 5}}, {{-2}, {-2}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5c：acc_face unknown rank、其余 known 输入逐维不一致 → 输出仍透传 acc_face shape（[-2]）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_known_conflict_passthrough)
{
    auto para = MakeParaCustom({{{-2}, {-2}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 5, 3}, {4, 5, 3}}, {{-2}, {-2}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5c2：acc_face unknown rank、其余 known 输入 rank 不一致 → 输出仍透传 acc_face shape（[-2]）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_known_rank_conflict_passthrough)
{
    auto para = MakeParaCustom({{{-2}, {-2}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 4}, {4, 4}}, {{-2}, {-2}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5d：acc_face unknown rank、known 输入 rank=2 → 输出仍透传 acc_face shape（[-2]）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_known_rank2_passthrough)
{
    auto para = MakeParaCustom({{{-2}, {-2}}, {{4, 3}, {4, 3}}, {{-2}, {-2}}, {{-2}, {-2}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5e：真 rank-0 标量（GetDimNum()==0）→ 输出继承标量 shape，成功
TEST_F(BlendFaceBgPartTwoInfershape, infershape_rank0_scalar_success)
{
    gert::StorageShape scalar = {{}, {}};
    auto para = MakePara(scalar, {{}, {}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 5f：acc_face unknown rank、known 输入含空维（dim=0）→ 输出仍透传 acc_face shape（[-2]）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_unknown_rank_known_empty_passthrough)
{
    auto para = MakeParaCustom({{{-2}, {-2}}, {{0, 4, 3}, {0, 4, 3}}, {{0, 4, 3}, {0, 4, 3}}, {{0, 4, 3}, {0, 4, 3}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 7：acc_mask rank 与 acc_face 不一致 → 透传 acc_face shape，SUCCESS（shape 一致性不做校验）
TEST_F(BlendFaceBgPartTwoInfershape, infershape_acc_mask_rank_mismatch_passthrough)
{
    auto para = MakeParaCustom(
        {{{4, 4, 3}, {4, 4, 3}}, {{4, 4}, {4, 4}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 4, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 8：max_mask 逐维 shape 与 acc_face 不一致 → 透传 acc_face shape，SUCCESS
TEST_F(BlendFaceBgPartTwoInfershape, infershape_max_mask_dim_mismatch_passthrough)
{
    auto para = MakeParaCustom(
        {{{4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 5, 3}, {4, 5, 3}}, {{4, 4, 3}, {4, 4, 3}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 4, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// case 9：bg_img 逐维 shape 与 acc_face 不一致 → 透传 acc_face shape，SUCCESS
TEST_F(BlendFaceBgPartTwoInfershape, infershape_bg_img_dim_mismatch_passthrough)
{
    auto para = MakeParaCustom(
        {{{4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 4, 3}, {4, 4, 3}}, {{4, 4, 4}, {4, 4, 4}}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 4, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

namespace {
ge::op::BlendFaceBgPartTwo MakeVerifyOp(const std::vector<int64_t>& accFaceDims,
                                        const std::vector<int64_t>& otherDims = {4, 4, 3})
{
    ge::op::BlendFaceBgPartTwo op1("BlendFaceBgPartTwo");
    ge::TensorDesc accDesc;
    accDesc.SetShape(ge::Shape(accFaceDims));
    accDesc.SetDataType(ge::DT_FLOAT);
    op1.update_input_desc_acc_face(accDesc);
    ge::TensorDesc maskDesc;
    maskDesc.SetShape(ge::Shape(otherDims));
    maskDesc.SetDataType(ge::DT_FLOAT);
    op1.update_input_desc_acc_mask(maskDesc);
    op1.update_input_desc_max_mask(maskDesc);
    ge::TensorDesc bgDesc;
    bgDesc.SetShape(ge::Shape(otherDims));
    bgDesc.SetDataType(ge::DT_FLOAT);
    op1.update_input_desc_bg_img(bgDesc);
    op1.SetAttr("epsilon", 0.1f);
    return op1;
}
} // namespace

TEST_F(BlendFaceBgPartTwoInfershape, graph_verify_unknown_rank_exempted)
{
    // acc_face unknown rank（-2）、其余输入 rank=3：Verify 逐输入豁免 unknown-rank，校验通过
    auto op1 = MakeVerifyOp({-2});
    EXPECT_EQ(ops::Verify4BlendFaceBgPartTwo(op1), ge::GRAPH_SUCCESS);
}

TEST_F(BlendFaceBgPartTwoInfershape, graph_verify_rank3_pass)
{
    auto op1 = MakeVerifyOp({2, 4, 3});
    EXPECT_EQ(ops::Verify4BlendFaceBgPartTwo(op1), ge::GRAPH_SUCCESS);
}

TEST_F(BlendFaceBgPartTwoInfershape, graph_verify_rank_mismatch_rejected)
{
    // acc_face rank=2 → Verify rank=3 校验拒绝
    auto op1 = MakeVerifyOp({4, 3});
    EXPECT_EQ(ops::Verify4BlendFaceBgPartTwo(op1), ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartTwoInfershape, graph_verify_other_input_rank_mismatch_rejected)
{
    // acc_face rank=3、其余输入 rank=2 → Verify 四输入 rank=3 校验拒绝
    auto op1 = MakeVerifyOp({2, 4, 3}, {4, 3});
    EXPECT_EQ(ops::Verify4BlendFaceBgPartTwo(op1), ge::GRAPH_FAILED);
}

} // namespace BlendFaceBgPartTwoUT
