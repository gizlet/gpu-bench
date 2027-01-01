#version 450
layout(binding = 0) uniform sampler2D s;
layout(push_constant) uniform P { vec4 at; };
layout(location = 0) out vec4 color;
void main() {
    color = textureLod(s, at.xy, at.z);
}
