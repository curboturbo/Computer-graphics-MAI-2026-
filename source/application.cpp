#include "application.hpp"
#include "mymath.hpp"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>

#include <imgui.h>

namespace application {

namespace {

using mymath::vec3;
using mymath::mat4;

struct Vertex {
	vec3 position;
	vec3 normal;
};


struct SceneUBO {
	mat4 view_proj;
	float camera_pos[3];
	float pad0;
	float ambient_color[3];
	float pad1;
	float dir_light_direction[3];
	float dir_light_intensity;
	float dir_light_color[3];
	float pad4;
	uint32_t point_light_count;
	uint32_t spot_light_count;
	float pad2;
	float pad3;
};

struct ModelUBO {
	mat4 model;
	float albedo[3];
	float pad0;
	float specular_color[3];
	float shininess;
};

struct PointLightGPU {
	float position[3];
	float pad0;
	float color[3];
	float intensity;
};

struct SpotLightGPU {
	float position[3];
	float pad0;
	float direction[3];
	float pad1;
	float color[3];
	float intensity;
	float inner_cos;
	float outer_cos;
	float pad2;
	float pad3;
};

static_assert(sizeof(SceneUBO) == 144);
static_assert(sizeof(ModelUBO) == 96);
static_assert(sizeof(PointLightGPU) == 32);
static_assert(sizeof(SpotLightGPU) == 64);

constexpr uint32_t MAX_POINT_LIGHTS = 16;
constexpr uint32_t MAX_SPOT_LIGHTS = 16;

constexpr float PHI = 1.61803398875f;
constexpr float INV_PHI = 0.61803398875f;

const vec3 raw_positions[20] = {
	{  1,  1,  1 }, {  1,  1, -1 }, {  1, -1,  1 }, {  1, -1, -1 },
	{ -1,  1,  1 }, { -1,  1, -1 }, { -1, -1,  1 }, { -1, -1, -1 },
	{ 0,  INV_PHI,  PHI }, { 0,  INV_PHI, -PHI }, { 0, -INV_PHI,  PHI }, { 0, -INV_PHI, -PHI },
	{  INV_PHI,  PHI, 0 }, { -INV_PHI,  PHI, 0 }, {  INV_PHI, -PHI, 0 }, { -INV_PHI, -PHI, 0 },
	{  PHI, 0,  INV_PHI }, { -PHI, 0,  INV_PHI }, {  PHI, 0, -INV_PHI }, { -PHI, 0, -INV_PHI },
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

vec3 computeFaceNormal(const vec3& a, const vec3& b, const vec3& c) {
	return mymath::normalize(mymath::cross(b - a, c - a));
}

void buildGeometry() {
	vertices.clear();
	indices.clear();

	for (const auto& face : faces) {
		vec3 p0 = raw_positions[face[0]];
		vec3 p1 = raw_positions[face[1]];
		vec3 p2 = raw_positions[face[2]];
		vec3 n = computeFaceNormal(p0, p2, p1);

		uint16_t base = uint16_t(vertices.size());
		for (int i = 0; i < 5; ++i) {
			vertices.push_back({ raw_positions[face[i]], n });
		}

		indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
		indices.push_back(base + 0); indices.push_back(base + 3); indices.push_back(base + 2);
		indices.push_back(base + 0); indices.push_back(base + 4); indices.push_back(base + 3);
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

VkDescriptorSetLayout scene_set_layout;
VkDescriptorSet scene_set;
VkBuffer scene_ubo_buffer;
VmaAllocation scene_ubo_allocation;
void* scene_ubo_mapped;
VkBuffer point_lights_buffer;
VmaAllocation point_lights_allocation;
void* point_lights_mapped;
VkBuffer spot_lights_buffer;
VmaAllocation spot_lights_allocation;
void* spot_lights_mapped;

VkDescriptorSetLayout model_set_layout;
VkDescriptorSet model_set;
VkBuffer model_ubo_buffer;
VmaAllocation model_ubo_allocation;
void* model_ubo_mapped;

VkDescriptorPool descriptor_pool;


float material_albedo[3] = { 0.8f, 0.3f, 0.3f };
float material_specular[3] = { 1.0f, 1.0f, 1.0f };
float material_shininess = 32.0f;

float ambient_color[3] = { 0.06f, 0.06f, 0.08f };


struct PointLightCPU {
	float position[3] = { 0.0f, 2.0f, 0.0f };
	float color[3] = { 1.0f, 1.0f, 1.0f };
	float intensity = 3.0f;
};
std::vector<PointLightCPU> point_lights;

struct SpotLightCPU {
	float position[3] = { 0.0f, 3.0f, 0.0f };
	float direction[3] = { 0.0f, -1.0f, 0.0f };
	float color[3] = { 1.0f, 1.0f, 1.0f };
	float intensity = 5.0f;
	float inner_angle_deg = 15.0f;
	float outer_angle_deg = 25.0f;
};
std::vector<SpotLightCPU> spot_lights;


float dir_light_direction[3] = { -0.4f, -1.0f, -0.3f };
float dir_light_color[3] = { 1.0f, 1.0f, 1.0f };
float dir_light_intensity = 0.8f;


float camera_position[3] = { 0.0f, 1.5f, 6.0f };
float camera_yaw_deg = 0.0f;
float camera_pitch_deg = -15.0f;
float camera_fov_deg = 60.0f;
float camera_move_speed = 3.0f;


float object_rotation_deg[3] = { 0.0f, 0.0f, 0.0f };
bool auto_rotate = true;
double rotation_time = 0.0;
double last_time = 0.0;
bool first_update = true;

std::vector<char> readFile(const char* path) {
	std::vector<char> data;
	FILE* file = fopen(path, "rb");
	if (!file) return data;
	fseek(file, 0, SEEK_END);
	long size = ftell(file);
	fseek(file, 0, SEEK_SET);
	data.resize(size_t(size));
	fread(data.data(), 1, size_t(size), file);
	fclose(file);
	return data;
}

VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code) {
	VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};
	VkShaderModule module;
	if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
	return module;
}

bool createBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                   VkBuffer& buffer, VmaAllocation& allocation, void** out_mapped) {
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
	if (out_mapped) *out_mapped = info.pMappedData;
	return true;
}

vec3 cameraPosition() {
	return vec3(camera_position[0], camera_position[1], camera_position[2]);
}

vec3 cameraForward() {
	float yaw = mymath::radians(camera_yaw_deg);
	float pitch = mymath::radians(camera_pitch_deg);
	return vec3(
		std::cos(pitch) * std::sin(yaw),
		std::sin(pitch),
		-std::cos(pitch) * std::cos(yaw)
	);
}

}

bool initialize() {
	auto& context = graphics::internal::context;

	buildGeometry();

	auto vert_code = readFile("shaders/lighting.vert.spv");
	auto frag_code = readFile("shaders/lighting.frag.spv");
	if (vert_code.empty() || frag_code.empty()) return false;

	vert_shader_module = createShaderModule(context.device, vert_code);
	frag_shader_module = createShaderModule(context.device, frag_code);
	if (vert_shader_module == VK_NULL_HANDLE || frag_shader_module == VK_NULL_HANDLE) return false;

	if (!createBuffer(context.allocator, vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
	                   vertex_buffer, vertex_buffer_allocation, nullptr)) return false;
	{
		void* mapped;
		VmaAllocationInfo info;
		vmaGetAllocationInfo(context.allocator, vertex_buffer_allocation, &info);
		mapped = info.pMappedData;
		memcpy(mapped, vertices.data(), vertices.size() * sizeof(Vertex));
		vmaFlushAllocation(context.allocator, vertex_buffer_allocation, 0, VK_WHOLE_SIZE);
	}

	if (!createBuffer(context.allocator, indices.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
	                   index_buffer, index_buffer_allocation, nullptr)) return false;
	{
		VmaAllocationInfo info;
		vmaGetAllocationInfo(context.allocator, index_buffer_allocation, &info);
		memcpy(info.pMappedData, indices.data(), indices.size() * sizeof(uint16_t));
		vmaFlushAllocation(context.allocator, index_buffer_allocation, 0, VK_WHOLE_SIZE);
	}

	if (!createBuffer(context.allocator, sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                   scene_ubo_buffer, scene_ubo_allocation, &scene_ubo_mapped)) return false;

	if (!createBuffer(context.allocator, MAX_POINT_LIGHTS * sizeof(PointLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                   point_lights_buffer, point_lights_allocation, &point_lights_mapped)) return false;

	if (!createBuffer(context.allocator, MAX_SPOT_LIGHTS * sizeof(SpotLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                   spot_lights_buffer, spot_lights_allocation, &spot_lights_mapped)) return false;

	if (!createBuffer(context.allocator, sizeof(ModelUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                   model_ubo_buffer, model_ubo_allocation, &model_ubo_mapped)) return false;

	VkDescriptorSetLayoutBinding scene_bindings[] = {
		{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
	};
	VkDescriptorSetLayoutCreateInfo scene_layout_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3, .pBindings = scene_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_ci, nullptr, &scene_set_layout) != VK_SUCCESS) {
		return false;
	}

	VkDescriptorSetLayoutBinding model_binding = {
		.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorSetLayoutCreateInfo model_layout_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1, .pBindings = &model_binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &model_layout_ci, nullptr, &model_set_layout) != VK_SUCCESS) {
		return false;
	}

	VkDescriptorPoolSize pool_sizes[] = {
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2 },
		{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
	};
	VkDescriptorPoolCreateInfo pool_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = 2, .pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(context.device, &pool_ci, nullptr, &descriptor_pool) != VK_SUCCESS) return false;

	VkDescriptorSetAllocateInfo scene_alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &scene_set_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &scene_alloc, &scene_set) != VK_SUCCESS) return false;

	VkDescriptorSetAllocateInfo model_alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool, .descriptorSetCount = 1, .pSetLayouts = &model_set_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &model_alloc, &model_set) != VK_SUCCESS) return false;

	VkDescriptorBufferInfo scene_ubo_info = { .buffer = scene_ubo_buffer, .offset = 0, .range = sizeof(SceneUBO) };
	VkDescriptorBufferInfo point_lights_info = { .buffer = point_lights_buffer, .offset = 0, .range = VK_WHOLE_SIZE };
	VkDescriptorBufferInfo spot_lights_info = { .buffer = spot_lights_buffer, .offset = 0, .range = VK_WHOLE_SIZE };
	VkDescriptorBufferInfo model_ubo_info = { .buffer = model_ubo_buffer, .offset = 0, .range = sizeof(ModelUBO) };

	VkWriteDescriptorSet writes[] = {
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 0,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &scene_ubo_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 1,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &point_lights_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 2,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &spot_lights_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = model_set, .dstBinding = 0,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &model_ubo_info },
	};
	vkUpdateDescriptorSets(context.device, 4, writes, 0, nullptr);

	VkPipelineShaderStageCreateInfo stages[] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert_shader_module, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag_shader_module, .pName = "main" },
	};

	VkVertexInputBindingDescription binding = {
		.binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	VkVertexInputAttributeDescription attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal) },
	};
	VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = attributes,
	};

	VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};

	VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS,
	};

	VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                   VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1, .pAttachments = &color_blend_attachment,
	};

	VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2, .pDynamicStates = dynamic_states,
	};

	VkDescriptorSetLayout set_layouts[] = { scene_set_layout, model_set_layout };
	VkPipelineLayoutCreateInfo pl_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2, .pSetLayouts = set_layouts,
	};
	if (vkCreatePipelineLayout(context.device, &pl_layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2, .pStages = stages,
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
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) != VK_SUCCESS) {
		return false;
	}

	point_lights.push_back(PointLightCPU{});
	spot_lights.push_back(SpotLightCPU{});

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

	vmaDestroyBuffer(context.allocator, model_ubo_buffer, model_ubo_allocation);
	vmaDestroyBuffer(context.allocator, spot_lights_buffer, spot_lights_allocation);
	vmaDestroyBuffer(context.allocator, point_lights_buffer, point_lights_allocation);
	vmaDestroyBuffer(context.allocator, scene_ubo_buffer, scene_ubo_allocation);
	vmaDestroyBuffer(context.allocator, index_buffer, index_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_buffer_allocation);

	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyShaderModule(context.device, frag_shader_module, nullptr);
	vkDestroyShaderModule(context.device, vert_shader_module, nullptr);
}

void update(double time) {
	if (first_update) { last_time = time; first_update = false; }
	double delta = time - last_time;
	last_time = time;
	if (auto_rotate) rotation_time += delta;

	if (!ImGui::GetIO().WantCaptureKeyboard) {
		vec3 forward = cameraForward();
		vec3 right = mymath::normalize(mymath::cross(forward, vec3(0.0f, 1.0f, 0.0f)));
		vec3 move(0.0f, 0.0f, 0.0f);
		if (ImGui::IsKeyDown(ImGuiKey_W)) move = move + forward;
		if (ImGui::IsKeyDown(ImGuiKey_S)) move = move - forward;
		if (ImGui::IsKeyDown(ImGuiKey_D)) move = move + right;
		if (ImGui::IsKeyDown(ImGuiKey_A)) move = move - right;
		if (ImGui::IsKeyDown(ImGuiKey_E)) move = move + vec3(0.0f, 1.0f, 0.0f);
		if (ImGui::IsKeyDown(ImGuiKey_Q)) move = move - vec3(0.0f, 1.0f, 0.0f);
		move = move * (camera_move_speed * float(delta));
		camera_position[0] += move.x;
		camera_position[1] += move.y;
		camera_position[2] += move.z;
	}

	ImGui::Begin("Camera & Lighting", nullptr, ImGuiWindowFlags_AlwaysVerticalScrollbar);

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::TextUnformatted("WASD - move, E/Q - up/down");
		ImGui::DragFloat3("Position", camera_position, 0.05f);
		ImGui::SliderFloat("Yaw (deg)", &camera_yaw_deg, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch (deg)", &camera_pitch_deg, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV (deg)", &camera_fov_deg, 20.0f, 100.0f);
		ImGui::SliderFloat("Move speed", &camera_move_speed, 0.5f, 10.0f);
	}

	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat3("Direction", dir_light_direction, -1.0f, 1.0f);
		ImGui::ColorEdit3("Color##dir", dir_light_color);
		ImGui::SliderFloat("Intensity##dir", &dir_light_intensity, 0.0f, 5.0f);
	}

	if (ImGui::CollapsingHeader("Object", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Auto-rotate", &auto_rotate);
		ImGui::SliderFloat3("Rotation (deg)", object_rotation_deg, -180.0f, 180.0f);
	}

	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Albedo", material_albedo);
		ImGui::ColorEdit3("Specular color", material_specular);
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
		ImGui::ColorEdit3("Ambient", ambient_color);
	}

	if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Add point light") && point_lights.size() < MAX_POINT_LIGHTS) {
			point_lights.push_back(PointLightCPU{});
		}
		ImGui::SameLine();
		if (ImGui::Button("Remove last point light") && !point_lights.empty()) {
			point_lights.pop_back();
		}

		for (size_t i = 0; i < point_lights.size(); ++i) {
			ImGui::PushID(int(i));
			if (ImGui::TreeNode((std::string("Point light #") + std::to_string(i)).c_str())) {
				ImGui::DragFloat3("Position", point_lights[i].position, 0.1f);
				ImGui::ColorEdit3("Color", point_lights[i].color);
				ImGui::SliderFloat("Intensity", &point_lights[i].intensity, 0.0f, 50.0f);
				ImGui::TreePop();
			}
			ImGui::PopID();
		}
	}

	if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button("Add spot light") && spot_lights.size() < MAX_SPOT_LIGHTS) {
			spot_lights.push_back(SpotLightCPU{});
		}
		ImGui::SameLine();
		if (ImGui::Button("Remove last spot light") && !spot_lights.empty()) {
			spot_lights.pop_back();
		}

		for (size_t i = 0; i < spot_lights.size(); ++i) {
			ImGui::PushID(int(i) + 1000);
			if (ImGui::TreeNode((std::string("Spot light #") + std::to_string(i)).c_str())) {
				ImGui::DragFloat3("Position", spot_lights[i].position, 0.1f);
				ImGui::DragFloat3("Direction", spot_lights[i].direction, 0.05f, -1.0f, 1.0f);
				ImGui::ColorEdit3("Color", spot_lights[i].color);
				ImGui::SliderFloat("Intensity", &spot_lights[i].intensity, 0.0f, 100.0f);
				ImGui::SliderFloat("Inner angle (deg)", &spot_lights[i].inner_angle_deg, 0.0f, 89.0f);
				ImGui::SliderFloat("Outer angle (deg)", &spot_lights[i].outer_angle_deg, 0.0f, 89.0f);
				if (spot_lights[i].outer_angle_deg < spot_lights[i].inner_angle_deg) {
					spot_lights[i].outer_angle_deg = spot_lights[i].inner_angle_deg;
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}
	}

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	VkCommandBufferBeginInfo begin_info = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.02f, 0.02f, 0.05f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	VkViewport viewport = {
		.width = float(context.swapchain_extent.width), .height = float(context.swapchain_extent.height),
		.minDepth = 0.0f, .maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	VkRect2D scissor = { .extent = context.swapchain_extent };
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);

	VkDescriptorSet sets[] = { scene_set, model_set };
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                         0, 2, sets, 0, nullptr);

	float aspect = float(context.swapchain_extent.width) / float(context.swapchain_extent.height);

	mat4 model = mat4::identity();
	model = mymath::rotate(model, mymath::radians(object_rotation_deg[0]), vec3(1, 0, 0));
	model = mymath::rotate(model, mymath::radians(object_rotation_deg[1]) + float(rotation_time) * 0.8f, vec3(0, 1, 0));
	model = mymath::rotate(model, mymath::radians(object_rotation_deg[2]), vec3(0, 0, 1));

	ModelUBO model_ubo{};
	model_ubo.model = model;
	model_ubo.albedo[0] = material_albedo[0]; model_ubo.albedo[1] = material_albedo[1]; model_ubo.albedo[2] = material_albedo[2];
	model_ubo.specular_color[0] = material_specular[0];
	model_ubo.specular_color[1] = material_specular[1];
	model_ubo.specular_color[2] = material_specular[2];
	model_ubo.shininess = material_shininess;
	memcpy(model_ubo_mapped, &model_ubo, sizeof(ModelUBO));
	vmaFlushAllocation(context.allocator, model_ubo_allocation, 0, VK_WHOLE_SIZE);

	vec3 cam_pos = cameraPosition();
	mat4 view = mymath::lookAt(cam_pos, cam_pos + cameraForward(), vec3(0.0f, 1.0f, 0.0f));
	mat4 proj = mymath::perspective(mymath::radians(camera_fov_deg), aspect, 0.1f, 100.0f);
	proj.m[1][1] *= -1.0f;
	mat4 view_proj = mymath::multiply(proj, view);

	SceneUBO scene_ubo{};
	scene_ubo.view_proj = view_proj;
	scene_ubo.camera_pos[0] = cam_pos.x; scene_ubo.camera_pos[1] = cam_pos.y; scene_ubo.camera_pos[2] = cam_pos.z;
	scene_ubo.ambient_color[0] = ambient_color[0];
	scene_ubo.ambient_color[1] = ambient_color[1];
	scene_ubo.ambient_color[2] = ambient_color[2];

	vec3 dir = vec3(dir_light_direction[0], dir_light_direction[1], dir_light_direction[2]);
	if (std::fabs(dir.x) + std::fabs(dir.y) + std::fabs(dir.z) < 1e-6f) dir = vec3(0.0f, -1.0f, 0.0f);
	dir = mymath::normalize(dir);
	scene_ubo.dir_light_direction[0] = dir.x;
	scene_ubo.dir_light_direction[1] = dir.y;
	scene_ubo.dir_light_direction[2] = dir.z;
	scene_ubo.dir_light_intensity = dir_light_intensity;
	scene_ubo.dir_light_color[0] = dir_light_color[0];
	scene_ubo.dir_light_color[1] = dir_light_color[1];
	scene_ubo.dir_light_color[2] = dir_light_color[2];

	scene_ubo.point_light_count = uint32_t(point_lights.size());
	scene_ubo.spot_light_count = uint32_t(spot_lights.size());
	memcpy(scene_ubo_mapped, &scene_ubo, sizeof(SceneUBO));
	vmaFlushAllocation(context.allocator, scene_ubo_allocation, 0, VK_WHOLE_SIZE);

	{
		std::vector<PointLightGPU> gpu_lights(point_lights.size());
		for (size_t i = 0; i < point_lights.size(); ++i) {
			gpu_lights[i].position[0] = point_lights[i].position[0];
			gpu_lights[i].position[1] = point_lights[i].position[1];
			gpu_lights[i].position[2] = point_lights[i].position[2];
			gpu_lights[i].color[0] = point_lights[i].color[0];
			gpu_lights[i].color[1] = point_lights[i].color[1];
			gpu_lights[i].color[2] = point_lights[i].color[2];
			gpu_lights[i].intensity = point_lights[i].intensity;
		}
		if (!gpu_lights.empty()) {
			memcpy(point_lights_mapped, gpu_lights.data(), gpu_lights.size() * sizeof(PointLightGPU));
			vmaFlushAllocation(context.allocator, point_lights_allocation, 0, VK_WHOLE_SIZE);
		}
	}

	{
		std::vector<SpotLightGPU> gpu_lights(spot_lights.size());
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			gpu_lights[i].position[0] = spot_lights[i].position[0];
			gpu_lights[i].position[1] = spot_lights[i].position[1];
			gpu_lights[i].position[2] = spot_lights[i].position[2];
			gpu_lights[i].direction[0] = spot_lights[i].direction[0];
			gpu_lights[i].direction[1] = spot_lights[i].direction[1];
			gpu_lights[i].direction[2] = spot_lights[i].direction[2];
			gpu_lights[i].color[0] = spot_lights[i].color[0];
			gpu_lights[i].color[1] = spot_lights[i].color[1];
			gpu_lights[i].color[2] = spot_lights[i].color[2];
			gpu_lights[i].intensity = spot_lights[i].intensity;
			gpu_lights[i].inner_cos = std::cos(mymath::radians(spot_lights[i].inner_angle_deg));
			gpu_lights[i].outer_cos = std::cos(mymath::radians(spot_lights[i].outer_angle_deg));
		}
		if (!gpu_lights.empty()) {
			memcpy(spot_lights_mapped, gpu_lights.data(), gpu_lights.size() * sizeof(SpotLightGPU));
			vmaFlushAllocation(context.allocator, spot_lights_allocation, 0, VK_WHOLE_SIZE);
		}
	}

	vkCmdDrawIndexed(fd.command_buffer, uint32_t(indices.size()), 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

}
