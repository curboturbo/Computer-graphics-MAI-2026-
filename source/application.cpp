#include "application.hpp"
#include "mymath.hpp"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include <imgui.h>

namespace application {

namespace {

using mymath::vec3;
using mymath::mat4;

struct Vertex {
	vec3 position;
	vec3 color;
};

struct PushConstants {
	mat4 mvp;
	float color[4];
};

constexpr float PHI=1.61803398875f;
constexpr float INV_PHI=0.61803398875f;

const vec3 raw_positions[20] = {
	{  1,  1,  1 },{  1,  1, -1 },{  1, -1,  1 },{  1, -1, -1 },
	{ -1,  1,  1 },{ -1,  1, -1 },{ -1, -1,  1 },{ -1, -1, -1 },
	{ 0,  INV_PHI,  PHI },{ 0,  INV_PHI, -PHI },{ 0, -INV_PHI,  PHI },{ 0, -INV_PHI, -PHI },
	{  INV_PHI,  PHI, 0 },{ -INV_PHI,  PHI, 0 },{  INV_PHI, -PHI, 0 },{ -INV_PHI, -PHI, 0 },
	{  PHI, 0,  INV_PHI },{ -PHI, 0,  INV_PHI },{  PHI, 0, -INV_PHI },{ -PHI, 0, -INV_PHI },
};

const int faces[12][5] = {
	{ 0,  8,  4, 13, 12 },
	{ 0, 12,  1, 18, 16 },
	{ 0, 16,  2, 10,  8 },
	{ 8, 10,  6, 17,  4 },
	{ 12, 13,  5,  9,  1 },
	{ 16, 18,  3, 14,  2 },
	{ 1,  9, 11,  3, 18 },
	{ 2, 14, 15,  6, 10 },
	{ 3, 11,  7, 15, 14 },
	{ 4, 17, 19,  5, 13 },
	{ 5, 19,  7, 11,  9 },
	{ 6, 15,  7, 19, 17 },
};

std::vector<Vertex> vertices;
std::vector<uint16_t> indices;

void buildGeometry() {
	vertices.resize(20);
	for (int i = 0; i < 20; ++i) {
		vec3 p = raw_positions[i];
		vec3 c = (p * (1.0f / PHI) + vec3(1.0f, 1.0f, 1.0f)) * 0.5f;
		vertices[i] = { p, c };
	}

	indices.clear();
	for (const auto& face : faces) {
		indices.push_back(uint16_t(face[0]));
		indices.push_back(uint16_t(face[1]));
		indices.push_back(uint16_t(face[2]));

		indices.push_back(uint16_t(face[0]));
		indices.push_back(uint16_t(face[2]));
		indices.push_back(uint16_t(face[3]));

		indices.push_back(uint16_t(face[0]));
		indices.push_back(uint16_t(face[3]));
		indices.push_back(uint16_t(face[4]));
	}
}

VkShaderModule vert_shader_module;
VkShaderModule frag_shader_module;
VkPipelineLayout pipeline_layout;
VkPipeline pipeline;

VkBuffer vertex_buffer;
VmaAllocation vertex_buffer_allocation;

VkBuffer index_buffer;
VmaAllocation index_buffer_allocation;

float manual_position[3] = { 0.0f, 0.0f, 0.0f };
float manual_rotation_deg[3] = { 0.0f, 0.0f, 0.0f };
float manual_scale[3] = { 1.0f, 1.0f, 1.0f };

float user_color[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
bool use_perspective = true;
float ortho_size = 3.0f;
bool animation_playing = true;
float animation_speed = 1.0f;
float trajectory_radius = 2.0f;
float trajectory_height = 0.75f;
double animation_time = 0.0;
double last_time = 0.0;
bool first_update = true;

std::vector<char> readFile(const char* path) {
	std::vector<char> data;
	FILE* file = fopen(path, "rb");
	if (!file) { return data; }
	fseek(file, 0, SEEK_END);
	long size = ftell(file);
	fseek(file, 0, SEEK_SET);
	data.resize(size_t(size));
	fread(data.data(), 1, size_t(size), file);
	fclose(file);

	return data;
}
VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
	VkShaderModuleCreateInfo info={
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};

	VkShaderModule module;
	if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS) {
		return VK_NULL_HANDLE;
	}
	return module;
}
bool createBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                   VkBuffer& buffer, VmaAllocation& allocation, const void* initial_data) {
	VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
	};

	VmaAllocationCreateInfo alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo info;
	if (vmaCreateBuffer(allocator, &buffer_info, &alloc_info, &buffer, &allocation, &info) != VK_SUCCESS) {
		return false;
	}

	memcpy(info.pMappedData, initial_data, size_t(size));
	vmaFlushAllocation(allocator, allocation, 0, VK_WHOLE_SIZE);

	return true;
}

}

bool initialize() {
	auto& context = graphics::internal::context;
	buildGeometry();

	auto vert_code = readFile("shaders/dodeca.vert.spv");
	auto frag_code = readFile("shaders/dodeca.frag.spv");

	if (vert_code.empty() || frag_code.empty()) { return false; }

	vert_shader_module = createShaderModule(context.device, vert_code);
	frag_shader_module = createShaderModule(context.device, frag_code);

	if (vert_shader_module == VK_NULL_HANDLE || frag_shader_module == VK_NULL_HANDLE){
		std::cout<<"ошибка 1 тут застреваем"<<std::endl;
		return false;
	}

	if (!createBuffer(context.allocator, vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	    vertex_buffer, vertex_buffer_allocation, vertices.data())){
		std::cout<<"ошибка 2 тут застреваем"<<std::endl;
		return false;
	}

	if (!createBuffer(context.allocator, indices.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	    index_buffer, index_buffer_allocation, indices.data())){
		std::cout<<"ошибка 3 тут застреваем"<<std::endl;
		return false;
	}

	VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert_shader_module,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag_shader_module,
			.pName = "main",
		},
	};

	VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	VkVertexInputAttributeDescription attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
	};
	VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = attributes,
	};
	VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_blend_attachment,
	};

	VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	VkPushConstantRange push_constant_range = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		.offset = 0,
		.size = sizeof(PushConstants),
	};
	VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant_range,
	};

	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		return false;
	}
	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) != VK_SUCCESS){
		std::cout<<"Не смогли собрать конвейер"<<std::endl;
		return false;
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vmaDestroyBuffer(context.allocator, index_buffer, index_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_buffer_allocation);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyShaderModule(context.device, frag_shader_module, nullptr);
	vkDestroyShaderModule(context.device, vert_shader_module, nullptr);
}

void update(double time) {
	if (first_update) {
		last_time = time;
		first_update = false;
	}

	double delta = time - last_time;
	last_time = time;

	if (animation_playing) { animation_time += delta * double(animation_speed);}
	ImGui::Begin("Dodecahedron Controls");
	if (ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::RadioButton("Perspective", use_perspective)) {
			use_perspective = true;
		}
		ImGui::SameLine();
		if (ImGui::RadioButton("Orthographic", !use_perspective)) {
			use_perspective = false;
		}
		if (!use_perspective){
			ImGui::SliderFloat("Ortho size", &ortho_size, 0.5f, 10.0f);
		}
	}

	if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat3("Position", manual_position, -5.0f, 5.0f);
		ImGui::SliderFloat3("Rotation (deg)", manual_rotation_deg, -180.0f, 180.0f);
		ImGui::SliderFloat3("Scale", manual_scale, 0.1f, 3.0f);
	}

	if (ImGui::CollapsingHeader("Color", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Tint", user_color);
	}

	if (ImGui::CollapsingHeader("Animation", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button(animation_playing ? "Pause" : "Play")) {
			animation_playing = !animation_playing;
		}
		ImGui::SliderFloat("Speed", &animation_speed, 0.0f, 5.0f);
		ImGui::SliderFloat("Trajectory radius", &trajectory_radius, 0.0f, 5.0f);
		ImGui::SliderFloat("Trajectory height", &trajectory_height, 0.0f, 3.0f);
	}
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd){
	auto& context = graphics::internal::context;

	VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	VkClearValue clear_values[2] = {};
	clear_values[0].color={{ 0.02f, 0.02f, 0.05f, 1.0f }};
	clear_values[1].depthStencil={1.0f, 0};

	VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	VkViewport viewport={
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	VkRect2D scissor = {
		.extent = context.swapchain_extent,
	};
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);

	float aspect = float(context.swapchain_extent.width) / float(context.swapchain_extent.height);

	float t = float(animation_time);
	vec3 trajectory_offset(
		trajectory_radius * std::cos(t),
		trajectory_height * std::sin(2.0f * t),
		trajectory_radius * std::sin(t)
	);
	float spin_angle = t * 1.5f;

	vec3 final_position = vec3(manual_position[0], manual_position[1], manual_position[2]) + trajectory_offset;

	mat4 model = mat4::identity();
	model = mymath::translate(model, final_position);
	model = mymath::rotate(model, mymath::radians(manual_rotation_deg[0]), vec3(1, 0, 0));
	model = mymath::rotate(model, mymath::radians(manual_rotation_deg[1]) + spin_angle, vec3(0, 1, 0));
	model = mymath::rotate(model, mymath::radians(manual_rotation_deg[2]), vec3(0, 0, 1));
	model = mymath::scale(model, vec3(manual_scale[0], manual_scale[1], manual_scale[2]));

	mat4 view = mymath::lookAt(vec3(4.0f, 3.5f, 4.0f), vec3(0.0f, 0.0f, 0.0f), vec3(0.0f, 1.0f, 0.0f));
	mat4 proj;
	if (use_perspective) {
		proj = mymath::perspective(mymath::radians(60.0f), aspect, 0.1f, 100.0f);
	} else {
		proj = mymath::ortho(-ortho_size * aspect, ortho_size * aspect,
		                      -ortho_size, ortho_size, 0.1f, 100.0f);
	}
	proj.m[1][1] *= -1.0f;

	mat4 mvp = mymath::multiply(mymath::multiply(proj, view), model);
	PushConstants pc;
	pc.mvp = mvp;
	pc.color[0] = user_color[0];
	pc.color[1] = user_color[1];
	pc.color[2] = user_color[2];
	pc.color[3] = user_color[3];
	vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,0, sizeof(PushConstants), &pc);
	vkCmdDrawIndexed(fd.command_buffer, uint32_t(indices.size()), 1, 0, 0, 0);
	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}
}
