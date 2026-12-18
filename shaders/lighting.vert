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
    mat4 light_view_proj;
} scene;

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec3 albedo;
    float pad0;
    vec3 specular_color;
    float shininess;
} model_data;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(location = 0) out vec3 fragPosition;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragUV;

// Конвейер теней задаёт true при создании. Цветной проход использует false.
layout(constant_id = 0) const bool depthOnly = false;

void main() {
    vec4 world_position = model_data.model * vec4(inPosition, 1.0);
    if (depthOnly) {
        // положение вершиы от света
        gl_Position = scene.light_view_proj * world_position;
        return;
    }

    fragPosition = world_position.xyz;
    fragNormal = mat3(transpose(inverse(model_data.model))) * inNormal;
    fragUV = inUV;
    gl_Position = scene.view_proj * world_position;
}
