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

// Та же карта глубины, которую C++ заполняет в renderShadowMap().
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

layout(set = 1, binding = 0) uniform ModelUBO {
    mat4 model;
    vec3 albedo;
    float pad0;
    vec3 specular_color;
    float shininess;
} model_data;

// Set 2: Текстурный материал
layout(set = 2, binding = 0) uniform sampler2D texSampler;

// Push-константы для пункта
layout(push_constant) uniform PushConstants {
    float time;
    int special_sampling;
} push;

layout(location = 0) in vec3 fragPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

float sunVisibility(vec3 worldPosition) {
    // Используем ту же матрицу света, что и при записи карты.
    vec4 lightClip = scene.light_view_proj * vec4(worldPosition, 1.0);
    vec3 lightNdc = lightClip.xyz / lightClip.w;
    // XY дают адрес в карте, Z — глубину проверяемой точки.
    vec2 shadowUV = lightNdc.xy * 0.5 + 0.5;
    if (any(lessThan(shadowUV, vec2(0.0))) || any(greaterThan(shadowUV, vec2(1.0)))
        || lightNdc.z < 0.0 || lightNdc.z >= 1.0) {
        return 1.0;
    }
    // Сэмплер сравнивает глубину точки с ближайшей глубиной из карты.
    return texture(shadowMap, vec3(shadowUV, lightNdc.z));
}

void main() {
    vec2 uv = fragUV;

    vec4 texColor;

    //  Если включено нетривиальное сэмплирование через UI
    if (push.special_sampling != 0) {
        // Анимированное искажение UV от времени (волны)
        vec2 distortedUV = uv + vec2(sin(uv.y * 10.0 + push.time * 2.0) * 0.03,
                                    cos(uv.x * 10.0 + push.time * 2.0) * 0.03);

        // Множественное сэмплирование (берем несколько точек из той же текстуры с разными UV)
        vec4 sample1 = texture(texSampler, distortedUV);
        vec4 sample2 = texture(texSampler, uv * 2.0 - vec2(push.time * 0.1, 0.0)); // с другими координатами

        // Модуляция цвета 
        vec3 tint = vec3(0.5 + 0.5 * sin(push.time + vec3(0.0, 2.0, 4.0)));
        
        // merge
        texColor = mix(sample1, sample2, 0.5) * vec4(tint, 1.0);
    } else {
        // Стандартное сэмплирование
        texColor = texture(texSampler, uv);
    }

    vec3 norm = normalize(fragNormal);
    vec3 lightDir = normalize(-scene.dir_light_direction);
    float diff = max(dot(norm, lightDir), 0.0);

    // В тени убираем прямой свет, сохраняя фоновое освещение.
    vec3 lighting = scene.ambient_color
        + sunVisibility(fragPosition) * diff * scene.dir_light_color * scene.dir_light_intensity;
    vec3 finalColor = texColor.rgb * model_data.albedo * lighting;

    outColor = vec4(finalColor, texColor.a);
}
