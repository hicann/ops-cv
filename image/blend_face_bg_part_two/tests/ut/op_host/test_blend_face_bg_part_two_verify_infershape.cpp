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
 * \file test_blend_face_bg_part_two_verify_infershape.cpp
 * \brief BlendFaceBgPartTwo 图模式 VerifyFunc / InferDataType UT。
 *
 * 说明：op_graph 源文件编译进独立 proto 库，op_host UT 运行时装载的 libophost_cv_ut.so 不含其
 * 注册项，VerifyFunc / InferDataType 无 Registry 直调入口；本用例沿用仓库 framework UT 的源码
 * 包含模式（common/tests/ut/framework/test_*_onnx_plugin.cpp 先例）将源文件编入用例，直接
 * 单测其静态函数。_infershape 后缀仅为匹配 add_infershape_ut_modules 的 GLOB 入口。
 *
 * 覆盖点：
 *   - VerifyFunc：校验四输入 dtype 组合与四输入 rank=3（unknown-rank 单元素 [-2] 豁免）；
 *     不校验四输入 shape 一致性与 epsilon 值域（负值/NaN/缺省/-0 均放行）；
 *     空 tensor（rank=3）与四输入逐维 shape 不一致（rank=3）放行，shape 一致性由 Tiling 层校验；
 *   - InferDataType：输出 dtype 恒 float32。
 */

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "../../../op_graph/blend_face_bg_part_two_graph_infer.cpp"
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace BlendFaceBgPartTwoUT {
using namespace ge;
using namespace ops;

static TensorDesc MakeDesc(const std::vector<int64_t>& dims, DataType dt = DT_FLOAT)
{
    return TensorDesc(Shape(dims), FORMAT_ND, dt);
}

static void SetInputDescs(ge::op::BlendFaceBgPartTwo& op, const TensorDesc& accFace, const TensorDesc& accMask,
                          const TensorDesc& maxMask, const TensorDesc& bgImg)
{
    EXPECT_EQ(op.update_input_desc_acc_face(accFace), GRAPH_SUCCESS);
    EXPECT_EQ(op.update_input_desc_acc_mask(accMask), GRAPH_SUCCESS);
    EXPECT_EQ(op.update_input_desc_max_mask(maxMask), GRAPH_SUCCESS);
    EXPECT_EQ(op.update_input_desc_bg_img(bgImg), GRAPH_SUCCESS);
}

class BlendFaceBgPartTwoVerify : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// rank=3 且四输入一致 → 校验通过
TEST_F(BlendFaceBgPartTwoVerify, verify_rank3_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(1.0e-12f);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// bg_img=uint8 合法组合 → 校验通过
TEST_F(BlendFaceBgPartTwoVerify, verify_bg_img_uint8_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc fp32Desc = MakeDesc({8, 8, 3});
    SetInputDescs(op, fp32Desc, fp32Desc, fp32Desc, MakeDesc({8, 8, 3}, DT_UINT8));
    op.set_attr_epsilon(1.0e-12f);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// 缺省 epsilon（属性缺省 1e-12）→ 校验通过
TEST_F(BlendFaceBgPartTwoVerify, verify_epsilon_default_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// acc_face dtype 非 float32 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_acc_face_dtype_invalid)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, MakeDesc({4, 4, 3}, DT_UINT8), desc, desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// acc_mask dtype 非 float32 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_acc_mask_dtype_invalid)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, MakeDesc({4, 4, 3}, DT_INT32), desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// max_mask dtype 非 float32 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_max_mask_dtype_invalid)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, MakeDesc({4, 4, 3}, DT_FLOAT16), desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// bg_img dtype 非 float32/uint8 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_bg_img_dtype_invalid)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, MakeDesc({4, 4, 3}, DT_INT32));
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// 真 rank-0 标量（GetDimNum()==0）→ rank≠3 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_rank0_scalar_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({});
    SetInputDescs(op, desc, desc, desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// rank=2 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_rank2_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({12, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// rank=4 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_rank4_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({2, 2, 4, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// 空 tensor（任意 dim==0，rank=3）→ 透传，SUCCESS（空 tensor 由 Tiling 支持）
TEST_F(BlendFaceBgPartTwoVerify, verify_empty_tensor_passthrough)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 0, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// unknown rank（单元素 [-2]，四输入均 unknown rank）→ 豁免 rank 校验，SUCCESS
TEST_F(BlendFaceBgPartTwoVerify, verify_unknown_rank_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({-2});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(1.0e-12f);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// acc_face unknown rank（[-2]）+ 其余输入 rank=3 → 逐输入豁免，SUCCESS
TEST_F(BlendFaceBgPartTwoVerify, verify_unknown_rank_mixed_known_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc unknownDesc = MakeDesc({-2});
    TensorDesc knownDesc = MakeDesc({4, 4, 3});
    SetInputDescs(op, unknownDesc, knownDesc, knownDesc, knownDesc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// acc_face rank=3 + 部分输入 unknown rank（[-2]）→ 逐输入豁免，SUCCESS
TEST_F(BlendFaceBgPartTwoVerify, verify_other_unknown_rank_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc knownDesc = MakeDesc({4, 4, 3});
    TensorDesc unknownDesc = MakeDesc({-2});
    SetInputDescs(op, knownDesc, unknownDesc, knownDesc, unknownDesc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// IsUnknownRank 以 GetDims() 原始维度列表判定：[-2] 为 unknown rank；空列表与确定 shape 均不是
TEST_F(BlendFaceBgPartTwoVerify, verify_unknown_rank_detection_semantics)
{
    EXPECT_TRUE(IsUnknownRank(Shape({-2})));
    EXPECT_FALSE(IsUnknownRank(Shape()));
    EXPECT_FALSE(IsUnknownRank(Shape({4, 4, 3})));
}

// rank-0 标量：GetDims().size()==0，不被误判为 unknown rank，按 rank≠3 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_scalar_rank_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({});
    SetInputDescs(op, desc, desc, desc, desc);
    EXPECT_FALSE(IsUnknownRank(desc.GetShape()));
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// 其余输入 rank 与 acc_face 不一致（acc_mask rank=2）→ 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_other_rank_mismatch_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, MakeDesc({16, 3}), desc, desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// max_mask rank=4 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_max_mask_rank_mismatch_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, MakeDesc({2, 2, 4, 3}), desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// bg_img rank=2 → 拒绝
TEST_F(BlendFaceBgPartTwoVerify, verify_bg_img_rank_mismatch_failed)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, MakeDesc({4, 4}));
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_FAILED);
}

// 其余输入逐维 shape 与 acc_face 不一致但 rank=3 → 透传，SUCCESS（shape 一致性由 Tiling 层校验拒绝）
TEST_F(BlendFaceBgPartTwoVerify, verify_dim_mismatch_passthrough)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, MakeDesc({4, 5, 3}), desc);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// bg_img 逐维 shape 与 acc_face 不一致但 rank=3 → 透传，SUCCESS（由 Tiling 层校验拒绝）
TEST_F(BlendFaceBgPartTwoVerify, verify_bg_dim_mismatch_passthrough)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, MakeDesc({4, 4, 4}));
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// epsilon=-1 → dtype 合法，校验通过（epsilon 值域不做校验）
TEST_F(BlendFaceBgPartTwoVerify, verify_epsilon_negative_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(-1.0f);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// epsilon=NaN → dtype 合法，校验通过（epsilon 值域不做校验）
TEST_F(BlendFaceBgPartTwoVerify, verify_epsilon_nan_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// unknown rank + epsilon=-1 → dtype 合法，校验通过
TEST_F(BlendFaceBgPartTwoVerify, verify_unknown_rank_epsilon_negative_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({-2});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(-1.0f);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// unknown rank + epsilon=NaN → dtype 合法，校验通过
TEST_F(BlendFaceBgPartTwoVerify, verify_unknown_rank_epsilon_nan_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({-2});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(std::numeric_limits<float>::quiet_NaN());
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// epsilon=-0.0 → 校验通过
TEST_F(BlendFaceBgPartTwoVerify, verify_epsilon_negative_zero_success)
{
    ge::op::BlendFaceBgPartTwo op;
    TensorDesc desc = MakeDesc({4, 4, 3});
    SetInputDescs(op, desc, desc, desc, desc);
    op.set_attr_epsilon(-0.0f);
    EXPECT_EQ(Verify4BlendFaceBgPartTwo(op), GRAPH_SUCCESS);
}

// InferDataType：输出 dtype 恒 float32（与 bg_img dtype 无关）
TEST_F(BlendFaceBgPartTwoVerify, infer_datatype_fused_img_float32)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("BlendFaceBgPartTwo").OpName("BlendFaceBgPartTwo").IONum(4, 1);
    builder.InputTensorDesc(0, DT_FLOAT, FORMAT_ND, FORMAT_ND);
    builder.InputTensorDesc(1, DT_FLOAT, FORMAT_ND, FORMAT_ND);
    builder.InputTensorDesc(2, DT_FLOAT, FORMAT_ND, FORMAT_ND);
    builder.InputTensorDesc(3, DT_UINT8, FORMAT_ND, FORMAT_ND);
    builder.OutputTensorDesc(0, FORMAT_ND, FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    context->SetOutputDataType(0, DT_UNDEFINED);

    EXPECT_EQ(InferDataType4BlendFaceBgPartTwo(context), GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), DT_FLOAT);
}

} // namespace BlendFaceBgPartTwoUT
