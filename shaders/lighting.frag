#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;

layout(location = 0) out vec4 outColor;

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

struct PointLight {
	vec3 position;
	float pad0;
	vec3 color;
	float intensity;
};

struct SpotLight {
	vec3 position;
	float pad0;
	vec3 direction;
	float pad1;
	vec3 color;
	float intensity;
	float inner_cos;
	float outer_cos;
	float pad2;
	float pad3;
};

layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight lights[];
} point_lights;

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight lights[];
} spot_lights;

layout(set = 1, binding = 0) uniform ModelUBO {
	mat4 model;
	vec3 albedo;
	float pad0;
	vec3 specular_color;
	float shininess;
} model_ubo;

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 light_color, float intensity) {
	vec3 halfVector = L + V;
	vec3 H = halfVector / max(length(halfVector), 0.0001);

	float NdotL = max(dot(N, L), 0.0);
	vec3 diffuse = model_ubo.albedo * light_color * intensity * NdotL;

	float NdotH = max(dot(N, H), 0.0);
	float spec = (NdotL > 0.0) ? pow(NdotH, model_ubo.shininess) : 0.0;
	vec3 specular = model_ubo.specular_color * light_color * intensity * spec;

	return diffuse + specular;
}

void main() {
	vec3 N = normalize(fragNormal);
	vec3 toCamera = scene.camera_pos - fragWorldPos;
	vec3 V = toCamera / max(length(toCamera), 0.0001);

	vec3 result = scene.ambient_color * model_ubo.albedo;

	{
		vec3 L = normalize(-scene.dir_light_direction);
		result += blinnPhong(N, V, L, scene.dir_light_color, scene.dir_light_intensity);
	}

	for (uint i = 0u; i < scene.point_light_count; ++i) {
		PointLight pl = point_lights.lights[i];
		vec3 to_light = pl.position - fragWorldPos;
		float dist = length(to_light);
		vec3 L = to_light / max(dist, 0.0001);
		float attenuation = 1.0 / max(dist * dist, 0.0001);

		result += blinnPhong(N, V, L, pl.color, pl.intensity * attenuation);
	}

	for (uint i = 0u; i < scene.spot_light_count; ++i) {
		SpotLight sl = spot_lights.lights[i];
		vec3 to_light = sl.position - fragWorldPos;
		float dist = length(to_light);
		vec3 L = to_light / max(dist, 0.0001);
		float attenuation = 1.0 / max(dist * dist, 0.0001);

		vec3 spotDirection = sl.direction / max(length(sl.direction), 0.0001);
		float cos_angle = dot(-L, spotDirection);
		float edge = sl.inner_cos > sl.outer_cos
			? smoothstep(sl.outer_cos, sl.inner_cos, cos_angle)
			: step(sl.outer_cos, cos_angle);

		result += blinnPhong(N, V, L, sl.color, sl.intensity * attenuation * edge);
	}

	outColor = vec4(result, 1.0);
}
