#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;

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

layout(set = 2, binding = 0) uniform sampler2D albedoSampler;

layout(push_constant) uniform PushConstants {
	float time;
	int special_sampling;
} pc;

vec3 blinnPhong(vec3 N, vec3 V, vec3 L, vec3 light_color, float intensity, vec3 tex_albedo) {
	vec3 H = normalize(L + V);

	float NdotL = max(dot(N, L), 0.0);
	vec3 diffuse = tex_albedo * light_color * intensity * NdotL;

	float NdotH = max(dot(N, H), 0.0);
	float spec = (NdotL > 0.0) ? pow(NdotH, model_ubo.shininess) : 0.0;
	vec3 specular = model_ubo.specular_color * light_color * intensity * spec;

	return diffuse + specular;
}

void main() {
	vec3 tex_albedo;

	if (pc.special_sampling == 1) {
		vec2 uv1 = fragTexCoord;
		uv1.x += sin(uv1.y * 12.0 + pc.time * 3.0) * 0.06;
		uv1.y += cos(uv1.x * 12.0 + pc.time * 2.5) * 0.06;

		vec2 uv2 = fragTexCoord * 2.0 + vec2(pc.time * 0.15, -pc.time * 0.1);
		vec3 sample1 = texture(albedoSampler, uv1).rgb;
		vec3 sample2 = texture(albedoSampler, uv2).rgb;

		vec3 tint = vec3(
			0.65 + 0.35 * sin(pc.time * 1.5),
			0.65 + 0.35 * sin(pc.time * 1.5 + 2.094),
			0.65 + 0.35 * sin(pc.time * 1.5 + 4.188)
		);

		tex_albedo = mix(sample1, sample2, 0.45) * tint * model_ubo.albedo;
	} else {
		tex_albedo = texture(albedoSampler, fragTexCoord).rgb * model_ubo.albedo;
	}

	vec3 N = normalize(fragNormal);
	vec3 V = normalize(scene.camera_pos - fragWorldPos);

	vec3 result = scene.ambient_color * tex_albedo;

	{
		vec3 L = normalize(-scene.dir_light_direction);
		result += blinnPhong(N, V, L, scene.dir_light_color, scene.dir_light_intensity, tex_albedo);
	}

	for (uint i = 0u; i < scene.point_light_count; ++i) {
		PointLight pl = point_lights.lights[i];
		vec3 to_light = pl.position - fragWorldPos;
		float dist = length(to_light);
		vec3 L = to_light / max(dist, 0.0001);
		float attenuation = 1.0 / max(dist * dist, 0.0001);

		result += blinnPhong(N, V, L, pl.color, pl.intensity * attenuation, tex_albedo);
	}

	for (uint i = 0u; i < scene.spot_light_count; ++i) {
		SpotLight sl = spot_lights.lights[i];
		vec3 to_light = sl.position - fragWorldPos;
		float dist = length(to_light);
		vec3 L = to_light / max(dist, 0.0001);
		float attenuation = 1.0 / max(dist * dist, 0.0001);

		float cos_angle = dot(normalize(-L), normalize(sl.direction));
		float edge = clamp((cos_angle - sl.outer_cos) / max(sl.inner_cos - sl.outer_cos, 0.0001), 0.0, 1.0);

		result += blinnPhong(N, V, L, sl.color, sl.intensity * attenuation * edge, tex_albedo);
	}

	outColor = vec4(result, 1.0);
}