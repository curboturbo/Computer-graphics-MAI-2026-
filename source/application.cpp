#include "application.hpp"
#include "mymath.hpp"

#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>

#include <imgui.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace application {

namespace {

using mymath::vec3;
using mymath::mat4;

struct vec2 {
	float x, y;
};

struct Vertex {
	vec3 position;
	vec3 normal;
	vec2 uv;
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
	// Общая матрица света для записи карты и сравнения глубин.
	mat4 light_view_proj;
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

// Структура материала текстуры (со своим уникальным дескрипторным сетом)
struct TextureMaterial {
	std::string name;
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

// Push-константы для управления нетривиальным сэмплированием и временем
struct PushConstants {
	float time;
	int32_t special_sampling;
};

// Описание объекта на сцене
struct SceneObject {
	std::string name;
	vec3 position = { 0.0f, 0.0f, 0.0f };
	vec3 rotation_deg = { 0.0f, 0.0f, 0.0f };
	vec3 scale = { 1.0f, 1.0f, 1.0f };
	int material_index = 0;
	bool special_sampling = false;
	bool auto_rotate = true;
	uint32_t first_index = 0;
	uint32_t index_count = 0;
};

constexpr uint32_t scene_object_count = 3;
// Разрешение карты фиксировано, охват сцены задаёт ортографическая проекция.
constexpr VkExtent2D shadow_extent = { 2048, 2048 };
float shadow_half_extent = 7.0f;
float shadow_bias_constant = 1.5f;
float shadow_bias_slope = 2.0f;
uint32_t floor_first_index;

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

// Процедурные UV-координаты для пятиугольника грани
const vec2 pentagon_uv[5] = {
	{ 0.5f, 0.0f },
	{ 1.0f, 0.4f },
	{ 0.8f, 1.0f },
	{ 0.2f, 1.0f },
	{ 0.0f, 0.4f },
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
			vertices.push_back({ raw_positions[face[i]], n, pentagon_uv[i] });
		}

		indices.push_back(base + 0); indices.push_back(base + 2); indices.push_back(base + 1);
		indices.push_back(base + 0); indices.push_back(base + 3); indices.push_back(base + 2);
		indices.push_back(base + 0); indices.push_back(base + 4); indices.push_back(base + 3);
	}

	// добаляем вершину пола (6 индексов для 2 треугольикво)
	floor_first_index = uint32_t(indices.size());
	const uint16_t base = uint16_t(vertices.size());
	const vec3 up = { 0.0f, 1.0f, 0.0f };
	vertices.push_back({ { -6.0f, 0.0f, -6.0f }, up, { 0.0f, 0.0f } });
	vertices.push_back({ { -6.0f, 0.0f,  6.0f }, up, { 0.0f, 4.0f } });
	vertices.push_back({ {  6.0f, 0.0f,  6.0f }, up, { 4.0f, 4.0f } });
	vertices.push_back({ {  6.0f, 0.0f, -6.0f }, up, { 4.0f, 0.0f } });
	for (uint16_t index : { 0, 1, 2, 0, 2, 3 }) {
		indices.push_back(base + index);
	}
}

VkShaderModule vert_shader_module;
VkShaderModule frag_shader_module;
VkPipelineLayout pipeline_layout;
VkPipeline pipeline;
VkPipeline shadow_pipeline;
VkFormat shadow_format;
VkImage shadow_image;
VmaAllocation shadow_allocation;
VkImageView shadow_view;
VkSampler shadow_sampler;
bool shadow_initialized;
uint32_t model_stride;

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

// Текстурные материалы и глобальный пул команд/дескрипторов
VkDescriptorSetLayout material_set_layout = VK_NULL_HANDLE;
std::vector<TextureMaterial> materials;
std::vector<SceneObject> scene_objects;

VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkCommandPool transfer_command_pool = VK_NULL_HANDLE;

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

double total_time = 0.0;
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

// Барьер для смены состояний изображения
void transitionImageLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout, VkImageLayout new_layout) {
	VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	VkPipelineStageFlags src_stage = 0;
	VkPipelineStageFlags dst_stage = 0;
	if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED && new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
		dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
	} else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL && new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		dst_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	}
	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// Загрузка текстуры из файла
bool createTextureMaterial(const std::string& name, const char* filepath, int fallback_pattern, TextureMaterial& out_mat,
    VkDescriptorSetLayout material_layout, VkDescriptorPool pool, VkCommandPool transfer_pool) {
	auto& context = graphics::internal::context;
	out_mat.name = name;
	int width = 0, height = 0, channels = 0;
	stbi_uc* pixels = stbi_load(filepath, &width, &height, &channels, STBI_rgb_alpha);
	std::vector<uint8_t> procedural_pixels;

	if (!pixels) {
		width = 256;
		height = 256;
		procedural_pixels.resize(width * height * 4);
		for (int y = 0; y < height; ++y) {
			for (int x = 0; x < width; ++x) {
				size_t idx = (y * width + x) * 4;
				if (fallback_pattern == 0) {
					bool checker = ((x / 32) + (y / 32)) % 2 == 0;
					procedural_pixels[idx + 0] = checker ? 230 : 45;
					procedural_pixels[idx + 1] = checker ? 235 : 95;
					procedural_pixels[idx + 2] = checker ? 245 : 180;
				} else if (fallback_pattern == 1) {
					bool stripe = ((x + y) / 16) % 2 == 0;
					procedural_pixels[idx + 0] = stripe ? 220 : 140;
					procedural_pixels[idx + 1] = stripe ? 110 : 55;
					procedural_pixels[idx + 2] = stripe ? 50  : 35;
				} else {
					bool grid = (x % 32 < 3) || (y % 32 < 3);
					procedural_pixels[idx + 0] = grid ? 60  : 25;
					procedural_pixels[idx + 1] = grid ? 240 : 60;
					procedural_pixels[idx + 2] = grid ? 170 : 50;
				}
				procedural_pixels[idx + 3] = 255;
			}
		}
		pixels = procedural_pixels.data();
	}
	VkDeviceSize image_size = VkDeviceSize(width) * VkDeviceSize(height) * 4;

	VkBuffer staging_buffer;
	VmaAllocation staging_alloc;
	void* mapped = nullptr;

	VkBufferCreateInfo buf_info = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = image_size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
	VmaAllocationCreateInfo alloc_info = { .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT, .usage = VMA_MEMORY_USAGE_AUTO };
	vmaCreateBuffer(context.allocator, &buf_info, &alloc_info, &staging_buffer, &staging_alloc, nullptr);
	vmaMapMemory(context.allocator, staging_alloc, &mapped);
	std::memcpy(mapped, pixels, size_t(image_size));
	vmaUnmapMemory(context.allocator, staging_alloc);
	if (procedural_pixels.empty()) stbi_image_free(pixels);

	VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = { uint32_t(width), uint32_t(height), 1 },
		.mipLevels = 1, .arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	VmaAllocationCreateInfo img_alloc_info = { .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
	vmaCreateImage(context.allocator, &image_info, &img_alloc_info, &out_mat.image, &out_mat.allocation, nullptr);

	VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out_mat.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .baseMipLevel = 0, .levelCount = 1, .baseArrayLayer = 0, .layerCount = 1 },
	};
	vkCreateImageView(context.device, &view_info, nullptr, &out_mat.view);

	VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
	};
	vkCreateSampler(context.device, &sampler_info, nullptr, &out_mat.sampler);

	VkCommandBufferAllocateInfo cmd_alloc_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = transfer_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer cmd_buf;
	vkAllocateCommandBuffers(context.device, &cmd_alloc_info, &cmd_buf);

	VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd_buf, &begin_info);

	transitionImageLayout(cmd_buf, out_mat.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

	VkBufferImageCopy region = {
		.bufferOffset = 0,
		.bufferRowLength = 0,
		.bufferImageHeight = 0,
		.imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1 },
		.imageOffset = { 0, 0, 0 },
		.imageExtent = { uint32_t(width), uint32_t(height), 1 },
	};
	vkCmdCopyBufferToImage(cmd_buf, staging_buffer, out_mat.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	transitionImageLayout(cmd_buf, out_mat.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

	vkEndCommandBuffer(cmd_buf);

	VkSubmitInfo submit_info = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cmd_buf,
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit_info, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);
	vkFreeCommandBuffers(context.device, transfer_pool, 1, &cmd_buf);

	VkDescriptorSetAllocateInfo set_alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &material_layout,
	};
	vkAllocateDescriptorSets(context.device, &set_alloc, &out_mat.descriptor_set);

	VkDescriptorImageInfo image_descriptor_info = {
		.sampler = out_mat.sampler,
		.imageView = out_mat.view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	VkWriteDescriptorSet descriptor_write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = out_mat.descriptor_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &image_descriptor_info,
	};
	vkUpdateDescriptorSets(context.device, 1, &descriptor_write, 0, nullptr);

	vmaDestroyBuffer(context.allocator, staging_buffer, staging_alloc);
	return true;
}


// создаём текстуру глубины и сэмплер сравнения.
bool createShadowMap(const graphics::internal::Context& context) {
	// выбор формата глубины
	// и набор возможностей фомрата 
	constexpr VkFormatFeatureFlags2 required_features =
		VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
		VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
		VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;

	// берем карту глубину 16,32 битовой глубины
	for (VkFormat format : { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM }) {
		VkFormatProperties3 properties3{ .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
		VkFormatProperties2 properties2{
			.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &properties3,
		};
		// свойства формат у видюхи
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties2);
		if ((properties3.optimalTilingFeatures & required_features) == required_features) {
			shadow_format = format;
			break;
		}
	}
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No sampled depth format for the shadow map\n";
		return false;
	}


	// делаем само изображение

	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format, // сюда ининцилизированный ранее формат
		.extent = { shadow_extent.width, shadow_extent.height, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};

	// пушим в карту памяти устрйоства
	const VmaAllocationCreateInfo allocation_info{ .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE };
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &shadow_image,
	                   &shadow_allocation, nullptr) != VK_SUCCESS) return false;

	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
	};


	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_view) != VK_SUCCESS) return false;

	// способ чтения глубины из карты в шейедер
	// делаем сэмплер
	const VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		// Проверка проходит, если точка ближе к свету, чем глубина из карты.
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	return vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) == VK_SUCCESS;
}

// Проход 1. Каждый кадр записываем ближайшую глубину со стороны света.
void renderShadowMap(VkCommandBuffer cmd) {
	constexpr auto depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	// Готовим карту к записи. После предыдущего кадра она была доступна для чтения.
	VkImageMemoryBarrier barrier{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = shadow_initialized ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT} : VkAccessFlags{},
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = shadow_initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
	};
	vkCmdPipelineBarrier(cmd, shadow_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
	                                             : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	// Через Dynamic Rendering подключаем только вложение глубины и очищаем его до 1.0.
	const VkRenderingAttachmentInfo depth_attachment{
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_view,
		.imageLayout = barrier.newLayout,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { 1.0f, 0 } },
	};
	const VkRenderingInfo rendering{
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { .extent = shadow_extent },
		.layerCount = 1,
		.pDepthAttachment = &depth_attachment,
	};
	vkCmdBeginRendering(cmd, &rendering);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
	const VkViewport viewport{ 0.0f, 0.0f, float(shadow_extent.width), float(shadow_extent.height), 0.0f, 1.0f };
	const VkRect2D scissor{ .extent = shadow_extent };
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);
	// Смещаем записываемую глубину, чтобы уменьшить ошибочное самозатенение.
	vkCmdSetDepthBias(cmd, shadow_bias_constant, 0.0f, shadow_bias_slope);

	const VkDescriptorSet sets[] = { scene_set, model_set };
	for (uint32_t i = 0; i < scene_objects.size(); ++i) {
		// Динамическое смещение выбирает матрицу текущего объекта.
		const uint32_t offset = i * model_stride;
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 2, sets, 1, &offset);
		const auto& object = scene_objects[i];
		vkCmdDrawIndexed(cmd, object.index_count, 1, object.first_index, 0, 0);
	}
	vkCmdEndRendering(cmd);

	// Синхронизируем запись глубины с чтением карты во фрагментном шейдере.
	barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(cmd, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	shadow_initialized = true;
}

} // namespace

bool initialize() {
	auto& context = graphics::internal::context;
	if (!createShadowMap(context)) return false;

	// Создаем пул для transfer-операций (загрузки текстур)
	VkCommandPoolCreateInfo cmd_pool_ci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (vkCreateCommandPool(context.device, &cmd_pool_ci, nullptr, &transfer_command_pool) != VK_SUCCESS) {
		return false;
	}

	buildGeometry();

	auto vert_code = readFile("shaders/lighting.vert.spv");
	auto frag_code = readFile("shaders/lighting.frag.spv");
	if (vert_code.empty() || frag_code.empty()) return false;

	vert_shader_module = createShaderModule(context.device, vert_code);
	frag_shader_module = createShaderModule(context.device, frag_code);
	if (vert_shader_module == VK_NULL_HANDLE || frag_shader_module == VK_NULL_HANDLE) return false;

	// Создание буферов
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

	VkPhysicalDeviceProperties device_properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &device_properties);
	const VkDeviceSize alignment = device_properties.limits.minUniformBufferOffsetAlignment;
	// У каждого объекта своя выровненная запись в общем буфере матриц.
	model_stride = uint32_t((sizeof(ModelUBO) + alignment - 1) & ~(alignment - 1));
	if (!createBuffer(context.allocator, model_stride * scene_object_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                   model_ubo_buffer, model_ubo_allocation, &model_ubo_mapped)) return false;

	// Дескрипторы
	VkDescriptorSetLayoutBinding scene_bindings[] = {
		{ .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
		{ .binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
		  .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
	};
	VkDescriptorSetLayoutCreateInfo scene_layout_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4, .pBindings = scene_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_ci, nullptr, &scene_set_layout) != VK_SUCCESS) return false;

	VkDescriptorSetLayoutBinding model_binding = {
		.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorSetLayoutCreateInfo model_layout_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1, .pBindings = &model_binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &model_layout_ci, nullptr, &model_set_layout) != VK_SUCCESS) return false;

	// Макет для текстурного материала (Set = 2)
	VkDescriptorSetLayoutBinding material_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorSetLayoutCreateInfo material_layout_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &material_binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &material_layout_ci, nullptr, &material_set_layout) != VK_SUCCESS) {
		return false;
	}

	// Пул дескрипторов (вместительный под множество текстур)
	VkDescriptorPoolSize pool_sizes[] = {
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1 },
		{ .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
		{ .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 10 },
	};
	VkDescriptorPoolCreateInfo pool_ci = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 12,
		.poolSizeCount = 4, .pPoolSizes = pool_sizes,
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
	// Карта и сэмплер доступны в lighting.frag через set 0, binding 3.
	const VkDescriptorImageInfo shadow_info{ shadow_sampler, shadow_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

	VkWriteDescriptorSet writes[] = {
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 0,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &scene_ubo_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 1,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &point_lights_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 2,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &spot_lights_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = model_set, .dstBinding = 0,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &model_ubo_info },
		{ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = scene_set, .dstBinding = 3,
		  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &shadow_info },
	};
	vkUpdateDescriptorSets(context.device, 5, writes, 0, nullptr);

	// Пайплайн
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
		{ .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,    .offset = offsetof(Vertex, uv) },
	};
	VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = attributes,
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

	// Объединяем все 3 сета в пайплайн-лейаут и добавляем Push-константы для фрагментного шейдера
	VkDescriptorSetLayout set_layouts[] = { scene_set_layout, model_set_layout, material_set_layout };
	VkPushConstantRange push_range = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(PushConstants),
	};
	VkPipelineLayoutCreateInfo pl_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 3, .pSetLayouts = set_layouts,
		.pushConstantRangeCount = 1, .pPushConstantRanges = &push_range,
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

	// Отдельный конвейер глубины использует lighting.vert со специализацией depthOnly = true.
	const VkBool32 depth_only = VK_TRUE;
	const VkSpecializationMapEntry depth_entry{ 0, 0, sizeof(depth_only) };
	const VkSpecializationInfo specialization{ 1, &depth_entry, sizeof(depth_only), &depth_only };
	stages[0].pSpecializationInfo = &specialization;
	const VkPipelineRenderingCreateInfo shadow_rendering{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_format,
	};
	const VkDynamicState shadow_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	dynamic_state.dynamicStateCount = 3;
	dynamic_state.pDynamicStates = shadow_states;
	rasterization.cullMode = VK_CULL_MODE_NONE;
	rasterization.depthBiasEnable = VK_TRUE;
	color_blend.attachmentCount = 0;
	color_blend.pAttachments = nullptr;
	pipeline_info.pNext = &shadow_rendering;
	pipeline_info.stageCount = 1;
	pipeline_info.renderPass = VK_NULL_HANDLE;
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &shadow_pipeline) != VK_SUCCESS) {
		return false;
	}

	point_lights.push_back(PointLightCPU{});
	spot_lights.push_back(SpotLightCPU{});

	// Загружаем несколько разных текстурных материалов
	materials.resize(3);
	if (!createTextureMaterial("Blue Checker", "textures/tex1.png", 0, materials[0], material_set_layout, descriptor_pool, transfer_command_pool)) return false;
	if (!createTextureMaterial("Terracotta Stripes", "textures/tex2.png", 1, materials[1], material_set_layout, descriptor_pool, transfer_command_pool)) return false;
	if (!createTextureMaterial("Emerald Grid", "textures/tex3.png", 2, materials[2], material_set_layout, descriptor_pool, transfer_command_pool)) return false;

	// Создаем объекты сцены
	scene_objects.clear();
	{
		SceneObject obj1;
		obj1.name = "Animated Dodecahedron";
		obj1.position = { -2.0f, 0.0f, 0.0f };
		obj1.material_index = 0;
		obj1.special_sampling = true; // Включает нетривиальное и множественное сэмплирование
		obj1.index_count = floor_first_index;
		scene_objects.push_back(obj1);

		SceneObject obj2;
		obj2.name = "Standard Dodecahedron";
		obj2.position = { 2.0f, 0.0f, 0.0f };
		obj2.material_index = 1;
		obj2.special_sampling = false;
		obj2.index_count = floor_first_index;
		scene_objects.push_back(obj2);
	}
	SceneObject floor;
	floor.name = "Floor";
	floor.position = { 0.0f, -1.8f, 0.0f };
	floor.material_index = 2;
	floor.auto_rotate = false;
	floor.first_index = floor_first_index;
	floor.index_count = uint32_t(indices.size()) - floor_first_index;
	scene_objects.push_back(floor);

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	// Очищаем все текстурные материалы
	for (auto& mat : materials) {
		if (mat.sampler) vkDestroySampler(context.device, mat.sampler, nullptr);
		if (mat.view) vkDestroyImageView(context.device, mat.view, nullptr);
		if (mat.image) vmaDestroyImage(context.allocator, mat.image, mat.allocation);
	}
	materials.clear();

	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, material_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	vkDestroyImageView(context.device, shadow_view, nullptr);
	if (shadow_image) vmaDestroyImage(context.allocator, shadow_image, shadow_allocation);

	vmaDestroyBuffer(context.allocator, model_ubo_buffer, model_ubo_allocation);
	vmaDestroyBuffer(context.allocator, spot_lights_buffer, spot_lights_allocation);
	vmaDestroyBuffer(context.allocator, point_lights_buffer, point_lights_allocation);
	vmaDestroyBuffer(context.allocator, scene_ubo_buffer, scene_ubo_allocation);
	vmaDestroyBuffer(context.allocator, index_buffer, index_buffer_allocation);
	vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_buffer_allocation);

	vkDestroyCommandPool(context.device, transfer_command_pool, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyShaderModule(context.device, frag_shader_module, nullptr);
	vkDestroyShaderModule(context.device, vert_shader_module, nullptr);
}

void update(double time) {
	if (first_update) { last_time = time; first_update = false; }
	double delta = time - last_time;
	last_time = time;
	total_time += delta;

	// Вращение объектов сцены
	for (auto& obj : scene_objects) {
		if (obj.auto_rotate) {
			obj.rotation_deg.y += float(delta) * 35.0f;
		}
	}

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

	ImGui::Begin("Shadow Mapping (Lab 4)", nullptr, ImGuiWindowFlags_AlwaysVerticalScrollbar);

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::TextUnformatted("WASD - move, E/Q - up/down");
		ImGui::DragFloat3("Position", camera_position, 0.05f);
		ImGui::SliderFloat("Yaw (deg)", &camera_yaw_deg, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch (deg)", &camera_pitch_deg, -89.0f, 89.0f);
		ImGui::SliderFloat("FOV (deg)", &camera_fov_deg, 20.0f, 100.0f);
	}

	// Настройки области покрытия карты и смещения глубины.
	if (ImGui::CollapsingHeader("Shadows", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Orthographic half extent", &shadow_half_extent, 2.0f, 20.0f);
		ImGui::SliderFloat("Depth bias constant", &shadow_bias_constant, 0.0f, 8.0f);
		ImGui::SliderFloat("Depth bias slope", &shadow_bias_slope, 0.0f, 8.0f);
	}

	// Интерфейс для выбора текстур и включения нетривиального сэмплирования
	if (ImGui::CollapsingHeader("Scene Objects & Materials", ImGuiTreeNodeFlags_DefaultOpen)) {
		std::vector<const char*> mat_names;
		for (const auto& m : materials) mat_names.push_back(m.name.c_str());

		for (size_t i = 0; i < scene_objects.size(); ++i) {
			ImGui::PushID(int(i));
			if (ImGui::TreeNodeEx(scene_objects[i].name.c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
				ImGui::Combo("Texture Material", &scene_objects[i].material_index, mat_names.data(), int(mat_names.size()));
				ImGui::Checkbox("Special Sampling (Task 2)", &scene_objects[i].special_sampling);
				ImGui::Checkbox("Auto-rotate", &scene_objects[i].auto_rotate);
				ImGui::DragFloat3("Position", &scene_objects[i].position.x, 0.05f);
				ImGui::SliderFloat3("Rotation", &scene_objects[i].rotation_deg.x, -180.0f, 180.0f);
				ImGui::TreePop();
			}
			ImGui::PopID();
		}
	}

	if (ImGui::CollapsingHeader("Material Tints", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::CollapsingHeader("Lights Configuration", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Dir Light Color", dir_light_color);
		ImGui::SliderFloat3("Dir Light Dir", dir_light_direction, -1.0f, 1.0f);
		ImGui::SliderFloat("Dir Light Intensity", &dir_light_intensity, 0.0f, 5.0f);

		ImGui::Separator();
		ImGui::Text("Point Lights (%zu)", point_lights.size());
		for (size_t i = 0; i < point_lights.size(); ++i) {
			ImGui::PushID(int(i + 100));
			ImGui::DragFloat3("Position", point_lights[i].position, 0.05f);
			ImGui::ColorEdit3("Color", point_lights[i].color);
			ImGui::SliderFloat("Intensity", &point_lights[i].intensity, 0.0f, 20.0f);
			ImGui::PopID();
		}

		ImGui::Separator();
		ImGui::Text("Spot Lights (%zu)", spot_lights.size());
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			ImGui::PushID(int(i + 200));
			ImGui::DragFloat3("Spot Pos", spot_lights[i].position, 0.05f);
			ImGui::SliderFloat3("Spot Dir", spot_lights[i].direction, -1.0f, 1.0f);
			ImGui::ColorEdit3("Spot Color", spot_lights[i].color);
			ImGui::SliderFloat("Spot Intensity", &spot_lights[i].intensity, 0.0f, 20.0f);
			ImGui::SliderFloat("Inner Angle", &spot_lights[i].inner_angle_deg, 1.0f, 45.0f);
			ImGui::SliderFloat("Outer Angle", &spot_lights[i].outer_angle_deg, 5.0f, 60.0f);
			ImGui::PopID();
		}
	}
		ImGui::ColorEdit3("Albedo", material_albedo);
		ImGui::ColorEdit3("Specular color", material_specular);
		ImGui::SliderFloat("Shininess", &material_shininess, 1.0f, 256.0f);
		ImGui::ColorEdit3("Ambient", ambient_color);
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
	VkViewport viewport = {
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	VkRect2D scissor = { .extent = context.swapchain_extent };

	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer, 0, VK_INDEX_TYPE_UINT16);

	float aspect = float(context.swapchain_extent.width) / float(context.swapchain_extent.height);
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
	const vec3 light_up = std::fabs(dir.y) > 0.99f ? vec3(0.0f, 0.0f, 1.0f) : vec3(0.0f, 1.0f, 0.0f);
	const vec3 light_target = { 0.0f, -0.5f, 0.0f };
	// Смотрим вдоль лучей света и используем ортографическую проекцию для параллельных лучей.
	const mat4 light_view = mymath::lookAt(light_target - dir * 16.0f, light_target, light_up);
	const float extent = shadow_half_extent;
	const mat4 light_proj = mymath::ortho(-extent, extent, -extent, extent, 0.1f, 35.0f);
	scene_ubo.light_view_proj = mymath::multiply(light_proj, light_view);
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
		}
	}

	for (uint32_t i = 0; i < scene_objects.size(); ++i) {
		const auto& obj = scene_objects[i];
		mat4 model = mat4::identity();
		model = mymath::translate(model, obj.position);
		model = mymath::rotate(model, mymath::radians(obj.rotation_deg.x), vec3(1, 0, 0));
		model = mymath::rotate(model, mymath::radians(obj.rotation_deg.y), vec3(0, 1, 0));
		model = mymath::rotate(model, mymath::radians(obj.rotation_deg.z), vec3(0, 0, 1));
		model = mymath::scale(model, obj.scale);

		ModelUBO model_ubo{};
		model_ubo.model = model;
		model_ubo.albedo[0] = material_albedo[0];
		model_ubo.albedo[1] = material_albedo[1];
		model_ubo.albedo[2] = material_albedo[2];
		model_ubo.specular_color[0] = material_specular[0];
		model_ubo.specular_color[1] = material_specular[1];
		model_ubo.specular_color[2] = material_specular[2];
		model_ubo.shininess = material_shininess;
		memcpy(static_cast<char*>(model_ubo_mapped) + i * model_stride, &model_ubo, sizeof(ModelUBO));
	}
	vmaFlushAllocation(context.allocator, model_ubo_allocation, 0, VK_WHOLE_SIZE);

	// карта глубины с матрицами текущего кадра.
	renderShadowMap(fd.command_buffer);

	//  от камеры и читаем готовую карту теней.
	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	for (uint32_t i = 0; i < scene_objects.size(); ++i) {
		const auto& obj = scene_objects[i];
		const uint32_t model_offset = i * model_stride;
		// Передаем Push-константы время
		PushConstants pc{};
		pc.time = float(total_time);
		pc.special_sampling = obj.special_sampling ? 1 : 0;
		vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants), &pc);

		// Привязываем все 3 дескрипторных сета (Set 0: Сцена, Set 1: Модель, Set 2: Выбранный материал текстуры)
		int mat_idx = std::clamp(obj.material_index, 0, int(materials.size()) - 1);
		VkDescriptorSet sets[] = { scene_set, model_set, materials[mat_idx].descriptor_set };
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 3, sets, 1, &model_offset);

		vkCmdDrawIndexed(fd.command_buffer, obj.index_count, 1, obj.first_index, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
