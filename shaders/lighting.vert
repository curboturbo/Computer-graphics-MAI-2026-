#version 450

layout(set = 0, binding = 0) uniform SceneUBO {
	mat4 view_proj;
	vec3 camera_pos;
	float pad0;
	vec3 ambient_color;
	float pad1;
	vec3 dir_light_direction;
	float dir_light_intensity;
	vec3 dir_light_color;
	float pad4;
	uint point_light_count;
	uint spot_light_count;
	float pad2;
	float pad3;
} scene;

layout(set = 1, binding = 0) uniform ModelUBO {
	mat4 model;
	vec3 albedo;
	float pad0;
	vec3 specular_color;
	float shininess;
} model_ubo;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;

void main() {
	vec4 world_pos = model_ubo.model * vec4(inPosition, 1.0);
	gl_Position = scene.view_proj * world_pos;

	fragWorldPos = world_pos.xyz;
	fragNormal = mat3(transpose(inverse(model_ubo.model))) * inNormal;
	fragTexCoord = inTexCoord;
}
