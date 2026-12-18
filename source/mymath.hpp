#pragma once

#include <cmath>

namespace mymath {

struct vec3 {
	float x, y, z;

	vec3() : x(0), y(0), z(0) {}
	vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

	vec3 operator+(const vec3& o) const { return { x + o.x, y + o.y, z + o.z }; }
	vec3 operator-(const vec3& o) const { return { x - o.x, y - o.y, z - o.z }; }
	vec3 operator*(float s) const { return { x * s, y * s, z * s }; }
};

inline vec3 normalize(const vec3& v) {
	float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
	if (len < 1e-8f) return v;
	return { v.x / len, v.y / len, v.z / len };
}

inline vec3 cross(const vec3& a, const vec3& b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

inline float dot(const vec3& a, const vec3& b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}


struct mat4 {
	float m[4][4];

	static mat4 identity() {
		mat4 r{};
		for (int c = 0; c < 4; ++c)
			for (int row = 0; row < 4; ++row)
				r.m[c][row] = (c == row) ? 1.0f : 0.0f;
		return r;
	}
};

inline mat4 multiply(const mat4& a, const mat4& b) {
	mat4 r{};
	for (int c = 0; c < 4; ++c) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k][row] * b.m[c][k];
			}
			r.m[c][row] = sum;
		}
	}
	return r;
}

inline mat4 translate(const mat4& base, const vec3& t) {
	mat4 r = base;
	mat4 tr = mat4::identity();
	tr.m[3][0] = t.x;
	tr.m[3][1] = t.y;
	tr.m[3][2] = t.z;
	return multiply(r, tr);
}

inline mat4 scale(const mat4& base, const vec3& s) {
	mat4 sc = mat4::identity();
	sc.m[0][0] = s.x;
	sc.m[1][1] = s.y;
	sc.m[2][2] = s.z;
	return multiply(base, sc);
}

inline mat4 rotate(const mat4& base, float angle, const vec3& axis_in) {
	vec3 axis = normalize(axis_in);
	float c = std::cos(angle);
	float s = std::sin(angle);
	float t = 1.0f - c;

	mat4 r = mat4::identity();
	r.m[0][0] = t * axis.x * axis.x + c;
	r.m[0][1] = t * axis.x * axis.y + s * axis.z;
	r.m[0][2] = t * axis.x * axis.z - s * axis.y;

	r.m[1][0] = t * axis.x * axis.y - s * axis.z;
	r.m[1][1] = t * axis.y * axis.y + c;
	r.m[1][2] = t * axis.y * axis.z + s * axis.x;

	r.m[2][0] = t * axis.x * axis.z + s * axis.y;
	r.m[2][1] = t * axis.y * axis.z - s * axis.x;
	r.m[2][2] = t * axis.z * axis.z + c;

	return multiply(base, r);
}

inline mat4 lookAt(const vec3& eye, const vec3& center, const vec3& up) {
	vec3 f = normalize(center - eye);
	vec3 s = normalize(cross(f, up));
	vec3 u = cross(s, f);

	mat4 r = mat4::identity();
	r.m[0][0] = s.x; r.m[1][0] = s.y; r.m[2][0] = s.z;
	r.m[0][1] = u.x; r.m[1][1] = u.y; r.m[2][1] = u.z;
	r.m[0][2] = -f.x; r.m[1][2] = -f.y; r.m[2][2] = -f.z;
	r.m[3][0] = -dot(s, eye);
	r.m[3][1] = -dot(u, eye);
	r.m[3][2] = dot(f, eye);
	return r;
}


inline mat4 perspective(float fovy_radians, float aspect, float near_plane, float far_plane) {
	mat4 r{};
	float tan_half_fovy = std::tan(fovy_radians * 0.5f);

	r.m[0][0] = 1.0f / (aspect * tan_half_fovy);
	r.m[1][1] = 1.0f / tan_half_fovy;
	r.m[2][2] = far_plane / (near_plane - far_plane);
	r.m[2][3] = -1.0f;
	r.m[3][2] = -(far_plane * near_plane) / (far_plane - near_plane);

	return r;
}

inline mat4 ortho(float left, float right, float bottom, float top, float near_plane, float far_plane) {
	mat4 r = mat4::identity();
	r.m[0][0] = 2.0f / (right - left);
	r.m[1][1] = 2.0f / (top - bottom);
	r.m[2][2] = -1.0f / (far_plane - near_plane);
	r.m[3][0] = -(right + left) / (right - left);
	r.m[3][1] = -(top + bottom) / (top - bottom);
	r.m[3][2] = -near_plane / (far_plane - near_plane);
	return r;
}

inline float radians(float degrees) {
	return degrees * 3.14159265358979323846f / 180.0f;
}

} // namespace mymath