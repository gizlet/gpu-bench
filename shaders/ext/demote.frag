#version 450
#extension GL_EXT_demote_to_helper_invocation : require
// Every other column goes away, and still helps its neighbor with the slope.
layout(location = 0) out vec4 color;
void main() {
    float there = gl_FragCoord.x * 0.25;
    if ((int(gl_FragCoord.x) & 1) == 1) demote;
    float slope = dFdx(there * there * 0.0 + there);
    color = vec4(helperInvocationEXT() ? 1.0 : 0.0, slope * 4.0, 0.0, 1.0);
}
