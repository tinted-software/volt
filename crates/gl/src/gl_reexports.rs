// Generated GLES C ABI re-exports
use core::ffi::*;
use volt_gpu::gles::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glMatrixMode(mode: GLenum) {
    volt_gpu::gles::glMatrixMode(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLoadIdentity() {
    volt_gpu::gles::glLoadIdentity()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPushMatrix() {
    volt_gpu::gles::glPushMatrix()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPopMatrix() {
    volt_gpu::gles::glPopMatrix()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTranslatef(x: GLfloat, y: GLfloat, z: GLfloat) {
    volt_gpu::gles::glTranslatef(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTranslated(x: GLdouble, y: GLdouble, z: GLdouble) {
    volt_gpu::gles::glTranslated(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glRotatef(angle: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    volt_gpu::gles::glRotatef(angle, x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glScalef(x: GLfloat, y: GLfloat, z: GLfloat) {
    volt_gpu::gles::glScalef(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glScaled(x: GLdouble, y: GLdouble, z: GLdouble) {
    volt_gpu::gles::glScaled(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glOrtho(
    left: GLdouble,
    right: GLdouble,
    bottom: GLdouble,
    top: GLdouble,
    near_val: GLdouble,
    far_val: GLdouble,
) {
    volt_gpu::gles::glOrtho(left, right, bottom, top, near_val, far_val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glOrthof(
    left: GLfloat,
    right: GLfloat,
    bottom: GLfloat,
    top: GLfloat,
    near_val: GLfloat,
    far_val: GLfloat,
) {
    volt_gpu::gles::glOrthof(left, right, bottom, top, near_val, far_val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFrustum(
    left: GLdouble,
    right: GLdouble,
    bottom: GLdouble,
    top: GLdouble,
    near_val: GLdouble,
    far_val: GLdouble,
) {
    volt_gpu::gles::glFrustum(left, right, bottom, top, near_val, far_val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFrustumf(
    left: GLfloat,
    right: GLfloat,
    bottom: GLfloat,
    top: GLfloat,
    near_val: GLfloat,
    far_val: GLfloat,
) {
    volt_gpu::gles::glFrustumf(left, right, bottom, top, near_val, far_val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glMultMatrixf(m: *const GLfloat) {
    volt_gpu::gles::glMultMatrixf(m)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLoadMatrixf(m: *const GLfloat) {
    volt_gpu::gles::glLoadMatrixf(m)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEnableClientState(array: GLenum) {
    volt_gpu::gles::glEnableClientState(array)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDisableClientState(array: GLenum) {
    volt_gpu::gles::glDisableClientState(array)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertexPointer(
    size: GLint,
    type_: GLenum,
    stride: GLsizei,
    pointer: *const c_void,
) {
    volt_gpu::gles::glVertexPointer(size, type_, stride, pointer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexCoordPointer(
    size: GLint,
    type_: GLenum,
    stride: GLsizei,
    pointer: *const c_void,
) {
    volt_gpu::gles::glTexCoordPointer(size, type_, stride, pointer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColorPointer(
    size: GLint,
    type_: GLenum,
    stride: GLsizei,
    pointer: *const c_void,
) {
    volt_gpu::gles::glColorPointer(size, type_, stride, pointer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glNormalPointer(type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    volt_gpu::gles::glNormalPointer(type_, stride, pointer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glClientActiveTexture(texture: GLenum) {
    volt_gpu::gles::glClientActiveTexture(texture)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDrawArrays(mode: GLenum, first: GLint, count: GLsizei) {
    volt_gpu::gles::glDrawArrays(mode, first, count)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDrawElements(
    mode: GLenum,
    count: GLsizei,
    type_: GLenum,
    indices: *const c_void,
) {
    volt_gpu::gles::glDrawElements(mode, count, type_, indices)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBegin(mode: GLenum) {
    volt_gpu::gles::glBegin(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEnd() {
    volt_gpu::gles::glEnd()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertex3f(x: GLfloat, y: GLfloat, z: GLfloat) {
    volt_gpu::gles::glVertex3f(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertex2f(x: GLfloat, y: GLfloat) {
    volt_gpu::gles::glVertex2f(x, y)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexCoord2f(u: GLfloat, v: GLfloat) {
    volt_gpu::gles::glTexCoord2f(u, v)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glMultiTexCoord2f(target: GLenum, s: GLfloat, t: GLfloat) {
    volt_gpu::gles::glMultiTexCoord2f(target, s, t)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glMultiTexCoord4f(
    target: GLenum,
    s: GLfloat,
    t: GLfloat,
    r: GLfloat,
    q: GLfloat,
) {
    volt_gpu::gles::glMultiTexCoord4f(target, s, t, r, q)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColor4f(r: GLfloat, g: GLfloat, b: GLfloat, a: GLfloat) {
    volt_gpu::gles::glColor4f(r, g, b, a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColor3f(r: GLfloat, g: GLfloat, b: GLfloat) {
    volt_gpu::gles::glColor3f(r, g, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColor4ub(r: GLubyte, g: GLubyte, b: GLubyte, a: GLubyte) {
    volt_gpu::gles::glColor4ub(r, g, b, a)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColor3ub(r: GLubyte, g: GLubyte, b: GLubyte) {
    volt_gpu::gles::glColor3ub(r, g, b)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColor4fv(v: *const GLfloat) {
    volt_gpu::gles::glColor4fv(v)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glNormal3f(x: GLfloat, y: GLfloat, z: GLfloat) {
    volt_gpu::gles::glNormal3f(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenLists(range: GLsizei) -> GLuint {
    volt_gpu::gles::glGenLists(range)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteLists(list: GLuint, range: GLsizei) {
    volt_gpu::gles::glDeleteLists(list, range)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glNewList(list: GLuint, mode: GLenum) {
    volt_gpu::gles::glNewList(list, mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEndList() {
    volt_gpu::gles::glEndList()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCallList(list: GLuint) {
    volt_gpu::gles::glCallList(list)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCallLists(n: GLsizei, type_: GLenum, lists: *const c_void) {
    volt_gpu::gles::glCallLists(n, type_, lists)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsList(list: GLuint) -> GLboolean {
    volt_gpu::gles::glIsList(list)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenTextures(n: GLsizei, textures: *mut GLuint) {
    volt_gpu::gles::glGenTextures(n, textures)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteTextures(n: GLsizei, textures: *const GLuint) {
    volt_gpu::gles::glDeleteTextures(n, textures)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindTexture(target: GLenum, texture: GLuint) {
    volt_gpu::gles::glBindTexture(target, texture)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexImage2D(
    target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    height: GLsizei,
    border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    volt_gpu::gles::glTexImage2D(
        target,
        level,
        internalformat,
        width,
        height,
        border,
        format,
        type_,
        pixels,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexSubImage2D(
    target: GLenum,
    level: GLint,
    xoffset: GLint,
    yoffset: GLint,
    width: GLsizei,
    height: GLsizei,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    volt_gpu::gles::glTexSubImage2D(
        target, level, xoffset, yoffset, width, height, format, type_, pixels,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexParameteri(target: GLenum, pname: GLenum, param: GLint) {
    volt_gpu::gles::glTexParameteri(target, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexParameterf(target: GLenum, pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glTexParameterf(target, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexParameteriv(target: GLenum, pname: GLenum, params: *const GLint) {
    volt_gpu::gles::glTexParameteriv(target, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexParameterfv(target: GLenum, pname: GLenum, params: *const GLfloat) {
    volt_gpu::gles::glTexParameterfv(target, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glActiveTexture(texture: GLenum) {
    volt_gpu::gles::glActiveTexture(texture)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexImage1D(
    target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    volt_gpu::gles::glTexImage1D(
        target,
        level,
        internalformat,
        width,
        border,
        format,
        type_,
        pixels,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexImage3D(
    target: GLenum,
    level: GLint,
    internalformat: GLint,
    width: GLsizei,
    height: GLsizei,
    depth: GLsizei,
    border: GLint,
    format: GLenum,
    type_: GLenum,
    pixels: *const c_void,
) {
    volt_gpu::gles::glTexImage3D(
        target,
        level,
        internalformat,
        width,
        height,
        depth,
        border,
        format,
        type_,
        pixels,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetTexLevelParameteri(
    target: GLenum,
    level: GLint,
    pname: GLenum,
    params: *mut GLint,
) {
    volt_gpu::gles::glGetTexLevelParameteri(target, level, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexGen(coord: GLenum, pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glTexGen(coord, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexGeni(coord: GLenum, pname: GLenum, param: GLint) {
    volt_gpu::gles::glTexGeni(coord, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexEnvf(target: GLenum, pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glTexEnvf(target, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexEnvi(target: GLenum, pname: GLenum, param: GLint) {
    volt_gpu::gles::glTexEnvi(target, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glTexEnvfv(target: GLenum, pname: GLenum, params: *const GLfloat) {
    volt_gpu::gles::glTexEnvfv(target, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEnable(cap: GLenum) {
    volt_gpu::gles::glEnable(cap)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDisable(cap: GLenum) {
    volt_gpu::gles::glDisable(cap)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsEnabled(cap: GLenum) -> GLboolean {
    volt_gpu::gles::glIsEnabled(cap)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glAlphaFunc(func: GLenum, ref_val: GLclampf) {
    volt_gpu::gles::glAlphaFunc(func, ref_val)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBlendFunc(sfactor: GLenum, dfactor: GLenum) {
    volt_gpu::gles::glBlendFunc(sfactor, dfactor)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBlendColor(
    red: GLclampf,
    green: GLclampf,
    blue: GLclampf,
    alpha: GLclampf,
) {
    volt_gpu::gles::glBlendColor(red, green, blue, alpha)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBlendFuncSeparate(
    srcRGB: GLenum,
    dstRGB: GLenum,
    srcAlpha: GLenum,
    dstAlpha: GLenum,
) {
    volt_gpu::gles::glBlendFuncSeparate(srcRGB, dstRGB, srcAlpha, dstAlpha)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDepthFunc(func: GLenum) {
    volt_gpu::gles::glDepthFunc(func)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDepthMask(flag: GLboolean) {
    volt_gpu::gles::glDepthMask(flag)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColorMask(
    red: GLboolean,
    green: GLboolean,
    blue: GLboolean,
    alpha: GLboolean,
) {
    volt_gpu::gles::glColorMask(red, green, blue, alpha)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCullFace(mode: GLenum) {
    volt_gpu::gles::glCullFace(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFrontFace(mode: GLenum) {
    volt_gpu::gles::glFrontFace(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPolygonOffset(factor: GLfloat, units: GLfloat) {
    volt_gpu::gles::glPolygonOffset(factor, units)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLineWidth(width: GLfloat) {
    volt_gpu::gles::glLineWidth(width)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPointSize(size: GLfloat) {
    volt_gpu::gles::glPointSize(size)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glShadeModel(mode: GLenum) {
    volt_gpu::gles::glShadeModel(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glColorMaterial(face: GLenum, mode: GLenum) {
    volt_gpu::gles::glColorMaterial(face, mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFogf(pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glFogf(pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFogfv(pname: GLenum, params: *const GLfloat) {
    volt_gpu::gles::glFogfv(pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFogi(pname: GLenum, param: GLint) {
    volt_gpu::gles::glFogi(pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFogx(pname: GLenum, param: GLfixed) {
    volt_gpu::gles::glFogx(pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFogxv(pname: GLenum, params: *const GLfixed) {
    volt_gpu::gles::glFogxv(pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glHint(target: GLenum, mode: GLenum) {
    volt_gpu::gles::glHint(target, mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDepthRangef(n: GLclampf, f: GLclampf) {
    volt_gpu::gles::glDepthRangef(n, f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDepthRange(n: GLclampd, f: GLclampd) {
    volt_gpu::gles::glDepthRange(n, f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDepthRangex(n: GLclampx, f: GLclampx) {
    volt_gpu::gles::glDepthRangex(n, f)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLightf(light: GLenum, pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glLightf(light, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLightfv(light: GLenum, pname: GLenum, params: *const GLfloat) {
    volt_gpu::gles::glLightfv(light, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLightModelf(pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glLightModelf(pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLightModelfv(pname: GLenum, params: *const GLfloat) {
    volt_gpu::gles::glLightModelfv(pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glMaterialf(face: GLenum, pname: GLenum, param: GLfloat) {
    volt_gpu::gles::glMaterialf(face, pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glMaterialfv(face: GLenum, pname: GLenum, params: *const GLfloat) {
    volt_gpu::gles::glMaterialfv(face, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glStencilFunc(func: GLenum, ref_val: GLint, mask: GLuint) {
    volt_gpu::gles::glStencilFunc(func, ref_val, mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glStencilMask(mask: GLuint) {
    volt_gpu::gles::glStencilMask(mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glStencilOp(fail: GLenum, zfail: GLenum, zpass: GLenum) {
    volt_gpu::gles::glStencilOp(fail, zfail, zpass)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glViewport(x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    volt_gpu::gles::glViewport(x, y, width, height)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glScissor(x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    volt_gpu::gles::glScissor(x, y, width, height)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glClearColor(
    red: GLclampf,
    green: GLclampf,
    blue: GLclampf,
    alpha: GLclampf,
) {
    volt_gpu::gles::glClearColor(red, green, blue, alpha)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glClearDepthf(depth: GLclampf) {
    volt_gpu::gles::glClearDepthf(depth)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glClearDepth(depth: GLclampd) {
    volt_gpu::gles::glClearDepth(depth)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glClearStencil(s: GLint) {
    volt_gpu::gles::glClearStencil(s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glClear(mask: GLbitfield) {
    volt_gpu::gles::glClear(mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPixelStorei(pname: GLenum, param: GLint) {
    volt_gpu::gles::glPixelStorei(pname, param)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glReadPixels(
    x: GLint,
    y: GLint,
    width: GLsizei,
    height: GLsizei,
    format: GLenum,
    type_: GLenum,
    pixels: *mut c_void,
) {
    volt_gpu::gles::glReadPixels(x, y, width, height, format, type_, pixels)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFlush() {
    volt_gpu::gles::glFlush()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFinish() {
    volt_gpu::gles::glFinish()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetIntegerv(pname: GLenum, params: *mut GLint) {
    volt_gpu::gles::glGetIntegerv(pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetFloatv(pname: GLenum, params: *mut GLfloat) {
    volt_gpu::gles::glGetFloatv(pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetBooleanv(pname: GLenum, params: *mut GLboolean) {
    volt_gpu::gles::glGetBooleanv(pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetString(name: GLenum) -> *const GLubyte {
    volt_gpu::gles::glGetString(name)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetError() -> GLenum {
    volt_gpu::gles::glGetError()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPushAttrib(mask: GLbitfield) {
    volt_gpu::gles::glPushAttrib(mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPopAttrib() {
    volt_gpu::gles::glPopAttrib()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPushClientAttrib(mask: GLbitfield) {
    volt_gpu::gles::glPushClientAttrib(mask)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPopClientAttrib() {
    volt_gpu::gles::glPopClientAttrib()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCreateShader(shader_type: GLenum) -> GLuint {
    volt_gpu::gles::glCreateShader(shader_type)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glShaderSource(
    shader: GLuint,
    count: GLsizei,
    string: *const *const GLchar,
    length: *const GLint,
) {
    volt_gpu::gles::glShaderSource(shader, count, string, length)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCompileShader(shader: GLuint) {
    volt_gpu::gles::glCompileShader(shader)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetShaderiv(shader: GLuint, pname: GLenum, params: *mut GLint) {
    volt_gpu::gles::glGetShaderiv(shader, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetShaderInfoLog(
    shader: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    info_log: *mut GLchar,
) {
    volt_gpu::gles::glGetShaderInfoLog(shader, buf_size, length, info_log)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteShader(shader: GLuint) {
    volt_gpu::gles::glDeleteShader(shader)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCreateProgram() -> GLuint {
    volt_gpu::gles::glCreateProgram()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glAttachShader(program: GLuint, shader: GLuint) {
    volt_gpu::gles::glAttachShader(program, shader)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDetachShader(program: GLuint, shader: GLuint) {
    volt_gpu::gles::glDetachShader(program, shader)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glLinkProgram(program: GLuint) {
    volt_gpu::gles::glLinkProgram(program)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetProgramiv(program: GLuint, pname: GLenum, params: *mut GLint) {
    volt_gpu::gles::glGetProgramiv(program, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetProgramInfoLog(
    program: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    info_log: *mut GLchar,
) {
    volt_gpu::gles::glGetProgramInfoLog(program, buf_size, length, info_log)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUseProgram(program: GLuint) {
    volt_gpu::gles::glUseProgram(program)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteProgram(program: GLuint) {
    volt_gpu::gles::glDeleteProgram(program)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetUniformLocation(program: GLuint, name: *const GLchar) -> GLint {
    volt_gpu::gles::glGetUniformLocation(program, name)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetAttribLocation(program: GLuint, name: *const GLchar) -> GLint {
    volt_gpu::gles::glGetAttribLocation(program, name)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform1f(location: GLint, v0: GLfloat) {
    volt_gpu::gles::glUniform1f(location, v0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform2f(location: GLint, v0: GLfloat, v1: GLfloat) {
    volt_gpu::gles::glUniform2f(location, v0, v1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform3f(location: GLint, v0: GLfloat, v1: GLfloat, v2: GLfloat) {
    volt_gpu::gles::glUniform3f(location, v0, v1, v2)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform4f(
    location: GLint,
    v0: GLfloat,
    v1: GLfloat,
    v2: GLfloat,
    v3: GLfloat,
) {
    volt_gpu::gles::glUniform4f(location, v0, v1, v2, v3)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform1i(location: GLint, v0: GLint) {
    volt_gpu::gles::glUniform1i(location, v0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform2i(location: GLint, v0: GLint, v1: GLint) {
    volt_gpu::gles::glUniform2i(location, v0, v1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform3i(location: GLint, v0: GLint, v1: GLint, v2: GLint) {
    volt_gpu::gles::glUniform3i(location, v0, v1, v2)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform4i(location: GLint, v0: GLint, v1: GLint, v2: GLint, v3: GLint) {
    volt_gpu::gles::glUniform4i(location, v0, v1, v2, v3)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniformMatrix4fv(
    location: GLint,
    count: GLsizei,
    transpose: GLboolean,
    value: *const GLfloat,
) {
    volt_gpu::gles::glUniformMatrix4fv(location, count, transpose, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenBuffers(n: GLsizei, buffers: *mut GLuint) {
    volt_gpu::gles::glGenBuffers(n, buffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenBuffersARB(n: GLsizei, buffers: *mut GLuint) {
    volt_gpu::gles::glGenBuffersARB(n, buffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindBuffer(target: GLenum, buffer: GLuint) {
    volt_gpu::gles::glBindBuffer(target, buffer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindBufferARB(target: GLenum, buffer: GLuint) {
    volt_gpu::gles::glBindBufferARB(target, buffer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBufferData(
    target: GLenum,
    size: GLsizeiptr,
    data: *const c_void,
    usage: GLenum,
) {
    volt_gpu::gles::glBufferData(target, size, data, usage)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBufferDataARB(
    target: GLenum,
    size: GLsizeiptr,
    data: *const c_void,
    usage: GLenum,
) {
    volt_gpu::gles::glBufferDataARB(target, size, data, usage)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBufferSubData(
    target: GLenum,
    offset: GLintptr,
    size: GLsizeiptr,
    data: *const c_void,
) {
    volt_gpu::gles::glBufferSubData(target, offset, size, data)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteBuffers(n: GLsizei, buffers: *const GLuint) {
    volt_gpu::gles::glDeleteBuffers(n, buffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteBuffersARB(n: GLsizei, buffers: *const GLuint) {
    volt_gpu::gles::glDeleteBuffersARB(n, buffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertexAttribPointer(
    index: GLuint,
    size: GLint,
    type_: GLenum,
    normalized: GLboolean,
    stride: GLsizei,
    pointer: *const c_void,
) {
    volt_gpu::gles::glVertexAttribPointer(index, size, type_, normalized, stride, pointer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEnableVertexAttribArray(index: GLuint) {
    volt_gpu::gles::glEnableVertexAttribArray(index)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDisableVertexAttribArray(index: GLuint) {
    volt_gpu::gles::glDisableVertexAttribArray(index)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenFramebuffers(n: GLsizei, framebuffers: *mut GLuint) {
    volt_gpu::gles::glGenFramebuffers(n, framebuffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindFramebuffer(target: GLenum, framebuffer: GLuint) {
    volt_gpu::gles::glBindFramebuffer(target, framebuffer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glFramebufferTexture2D(
    target: GLenum,
    attachment: GLenum,
    textarget: GLenum,
    texture: GLuint,
    level: GLint,
) {
    volt_gpu::gles::glFramebufferTexture2D(target, attachment, textarget, texture, level)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteFramebuffers(n: GLsizei, framebuffers: *const GLuint) {
    volt_gpu::gles::glDeleteFramebuffers(n, framebuffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glCheckFramebufferStatus(target: GLenum) -> GLenum {
    volt_gpu::gles::glCheckFramebufferStatus(target)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenRenderbuffers(n: GLsizei, renderbuffers: *mut GLuint) {
    volt_gpu::gles::glGenRenderbuffers(n, renderbuffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindRenderbuffer(target: GLenum, renderbuffer: GLuint) {
    volt_gpu::gles::glBindRenderbuffer(target, renderbuffer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glRenderbufferStorage(
    target: GLenum,
    internalformat: GLenum,
    width: GLsizei,
    height: GLsizei,
) {
    volt_gpu::gles::glRenderbufferStorage(target, internalformat, width, height)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteRenderbuffers(n: GLsizei, renderbuffers: *const GLuint) {
    volt_gpu::gles::glDeleteRenderbuffers(n, renderbuffers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenerateMipmap(target: GLenum) {
    volt_gpu::gles::glGenerateMipmap(target)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenQueries(n: GLsizei, ids: *mut GLuint) {
    volt_gpu::gles::glGenQueries(n, ids)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenQueriesARB(n: GLsizei, ids: *mut GLuint) {
    volt_gpu::gles::glGenQueriesARB(n, ids)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBeginQuery(target: GLenum, id: GLuint) {
    volt_gpu::gles::glBeginQuery(target, id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBeginQueryARB(target: GLenum, id: GLuint) {
    volt_gpu::gles::glBeginQueryARB(target, id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEndQuery(target: GLenum) {
    volt_gpu::gles::glEndQuery(target)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glEndQueryARB(target: GLenum) {
    volt_gpu::gles::glEndQueryARB(target)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetQueryObjectuiv(id: GLuint, pname: GLenum, params: *mut GLuint) {
    volt_gpu::gles::glGetQueryObjectuiv(id, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetQueryObjectuivARB(id: GLuint, pname: GLenum, params: *mut GLuint) {
    volt_gpu::gles::glGetQueryObjectuivARB(id, pname, params)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteQueries(n: GLsizei, ids: *const GLuint) {
    volt_gpu::gles::glDeleteQueries(n, ids)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteQueriesARB(n: GLsizei, ids: *const GLuint) {
    volt_gpu::gles::glDeleteQueriesARB(n, ids)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenVertexArrays(n: GLsizei, arrays: *mut GLuint) {
    volt_gpu::gles::glGenVertexArrays(n, arrays)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteVertexArrays(n: GLsizei, arrays: *const GLuint) {
    volt_gpu::gles::glDeleteVertexArrays(n, arrays)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindVertexArray(array: GLuint) {
    volt_gpu::gles::glBindVertexArray(array)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsVertexArray(array: GLuint) -> GLboolean {
    volt_gpu::gles::glIsVertexArray(array)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindAttribLocation(program: GLuint, index: GLuint, name: *const GLchar) {
    volt_gpu::gles::glBindAttribLocation(program, index, name)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBlendEquation(mode: GLenum) {
    volt_gpu::gles::glBlendEquation(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBlendEquationSeparate(modeRGB: GLenum, modeAlpha: GLenum) {
    volt_gpu::gles::glBlendEquationSeparate(modeRGB, modeAlpha)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glPolygonMode(face: GLenum, mode: GLenum) {
    volt_gpu::gles::glPolygonMode(face, mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDrawBuffer(mode: GLenum) {
    volt_gpu::gles::glDrawBuffer(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glReadBuffer(mode: GLenum) {
    volt_gpu::gles::glReadBuffer(mode)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDrawElementsBaseVertex(
    mode: GLenum,
    count: GLsizei,
    type_: GLenum,
    indices: *const c_void,
    basevertex: GLint,
) {
    volt_gpu::gles::glDrawElementsBaseVertex(mode, count, type_, indices, basevertex)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetStringi(name: GLenum, index: GLuint) -> *const GLubyte {
    volt_gpu::gles::glGetStringi(name, index)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsBuffer(buffer: GLuint) -> GLboolean {
    volt_gpu::gles::glIsBuffer(buffer)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsTexture(texture: GLuint) -> GLboolean {
    volt_gpu::gles::glIsTexture(texture)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsProgram(program: GLuint) -> GLboolean {
    volt_gpu::gles::glIsProgram(program)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glIsShader(shader: GLuint) -> GLboolean {
    volt_gpu::gles::glIsShader(shader)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform1fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    volt_gpu::gles::glUniform1fv(location, count, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform2fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    volt_gpu::gles::glUniform2fv(location, count, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform3fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    volt_gpu::gles::glUniform3fv(location, count, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniform4fv(location: GLint, count: GLsizei, value: *const GLfloat) {
    volt_gpu::gles::glUniform4fv(location, count, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glUniformMatrix3fv(
    location: GLint,
    count: GLsizei,
    transpose: GLboolean,
    value: *const GLfloat,
) {
    volt_gpu::gles::glUniformMatrix3fv(location, count, transpose, value)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetActiveUniform(
    program: GLuint,
    index: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    size: *mut GLint,
    type_: *mut GLenum,
    name: *mut GLchar,
) {
    volt_gpu::gles::glGetActiveUniform(program, index, buf_size, length, size, type_, name)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGetActiveAttrib(
    program: GLuint,
    index: GLuint,
    buf_size: GLsizei,
    length: *mut GLsizei,
    size: *mut GLint,
    type_: *mut GLenum,
    name: *mut GLchar,
) {
    volt_gpu::gles::glGetActiveAttrib(program, index, buf_size, length, size, type_, name)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertex2fv(v: *const GLfloat) {
    volt_gpu::gles::glVertex2fv(v)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertex3fv(v: *const GLfloat) {
    volt_gpu::gles::glVertex3fv(v)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertex2i(x: GLint, y: GLint) {
    volt_gpu::gles::glVertex2i(x, y)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glVertex3i(x: GLint, y: GLint, z: GLint) {
    volt_gpu::gles::glVertex3i(x, y, z)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glNormal3fv(v: *const GLfloat) {
    volt_gpu::gles::glNormal3fv(v)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glRectf(x1: GLfloat, y1: GLfloat, x2: GLfloat, y2: GLfloat) {
    volt_gpu::gles::glRectf(x1, y1, x2, y2)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glGenSamplers(n: GLsizei, samplers: *mut GLuint) {
    volt_gpu::gles::glGenSamplers(n, samplers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glDeleteSamplers(n: GLsizei, samplers: *const GLuint) {
    volt_gpu::gles::glDeleteSamplers(n, samplers)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glBindSampler(unit: GLuint, sampler: GLuint) {
    volt_gpu::gles::glBindSampler(unit, sampler)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn glSamplerParameteri(sampler: GLuint, pname: GLenum, param: GLint) {
    volt_gpu::gles::glSamplerParameteri(sampler, pname, param)
}
