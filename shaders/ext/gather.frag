#version 450
layout(binding = 0) uniform sampler2D s;
layout(push_constant) uniform P { vec2 offset; };
layout(location = 0) out vec4 color;
void main() {
    color = textureGatherOffset(s, vec2(0.5), ivec2(offset));
}
