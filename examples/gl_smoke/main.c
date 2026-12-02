/* Minimal headless EGL pbuffer + GLES 1.1 smoke test against libvolt_gl.so.
 *
 * Build & run via ./examples/gl_smoke/run.sh (with optional VOLT_AMDGPU=1).
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef void *EGLDisplay;
typedef void *EGLConfig;
typedef void *EGLContext;
typedef void *EGLSurface;
typedef int32_t EGLint;
typedef unsigned int EGLBoolean;
typedef unsigned int EGLenum;

#define EGL_DEFAULT_DISPLAY ((void *)0)
#define EGL_NO_DISPLAY      ((EGLDisplay)0)
#define EGL_NO_CONTEXT      ((EGLContext)0)
#define EGL_NO_SURFACE      ((EGLSurface)0)
#define EGL_NONE            0x3038
#define EGL_SURFACE_TYPE    0x3033
#define EGL_PBUFFER_BIT     0x0001
#define EGL_WIDTH           0x3057
#define EGL_HEIGHT          0x3056
#define EGL_OPENGL_ES_API   0x30A0

#define GL_COLOR_BUFFER_BIT 0x00004000
#define GL_TRIANGLES        0x0004
#define GL_FLOAT            0x1406
#define GL_UNSIGNED_BYTE    0x1401
#define GL_RGBA             0x1908
#define GL_VERTEX_ARRAY     0x8074
#define GL_COLOR_ARRAY      0x8076
#define GL_PROJECTION       0x1701
#define GL_MODELVIEW        0x1700

extern EGLDisplay eglGetDisplay(void *display_id);
extern EGLBoolean eglInitialize(EGLDisplay dpy, EGLint *major, EGLint *minor);
extern EGLBoolean eglBindAPI(EGLenum api);
extern EGLBoolean eglChooseConfig(EGLDisplay dpy, const EGLint *attrib_list,
                                  EGLConfig *configs, EGLint config_size,
                                  EGLint *num_config);
extern EGLSurface eglCreatePbufferSurface(EGLDisplay dpy, EGLConfig config,
                                          const EGLint *attrib_list);
extern EGLContext eglCreateContext(EGLDisplay dpy, EGLConfig config,
                                   EGLContext share_context,
                                   const EGLint *attrib_list);
extern EGLBoolean eglMakeCurrent(EGLDisplay dpy, EGLSurface draw,
                                 EGLSurface read, EGLContext ctx);
extern EGLBoolean eglSwapBuffers(EGLDisplay dpy, EGLSurface surface);
extern EGLBoolean eglDestroyContext(EGLDisplay dpy, EGLContext ctx);
extern EGLBoolean eglDestroySurface(EGLDisplay dpy, EGLSurface surface);
extern EGLBoolean eglTerminate(EGLDisplay dpy);

extern void glViewport(int x, int y, int w, int h);
extern void glMatrixMode(unsigned int mode);
extern void glLoadIdentity(void);
extern void glClearColor(float r, float g, float b, float a);
extern void glClear(unsigned int mask);
extern void glEnableClientState(unsigned int array);
extern void glVertexPointer(int size, unsigned int type, int stride, const void *ptr);
extern void glColorPointer(int size, unsigned int type, int stride, const void *ptr);
extern void glDrawArrays(unsigned int mode, int first, int count);
extern void glReadPixels(int x, int y, int w, int h, unsigned int format,
                         unsigned int type, void *pixels);

int main(void) {
    const int W = 64, H = 64;
    EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (dpy == EGL_NO_DISPLAY) {
        fprintf(stderr, "eglGetDisplay failed\n");
        return 1;
    }

    EGLint major = 0, minor = 0;
    if (!eglInitialize(dpy, &major, &minor)) {
        fprintf(stderr, "eglInitialize failed\n");
        return 1;
    }
    eglBindAPI(EGL_OPENGL_ES_API);

    const EGLint cfg_attrs[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_NONE };
    EGLConfig cfg = NULL;
    EGLint num_cfg = 0;
    if (!eglChooseConfig(dpy, cfg_attrs, &cfg, 1, &num_cfg) || num_cfg < 1) {
        fprintf(stderr, "eglChooseConfig failed\n");
        return 1;
    }

    const EGLint pbuf_attrs[] = { EGL_WIDTH, W, EGL_HEIGHT, H, EGL_NONE };
    EGLSurface surf = eglCreatePbufferSurface(dpy, cfg, pbuf_attrs);
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, NULL);
    if (surf == EGL_NO_SURFACE || ctx == EGL_NO_CONTEXT) {
        fprintf(stderr, "eglCreatePbufferSurface/Context failed\n");
        return 1;
    }
    if (!eglMakeCurrent(dpy, surf, surf, ctx)) {
        fprintf(stderr, "eglMakeCurrent failed\n");
        return 1;
    }

    glViewport(0, 0, W, H);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    static const float verts[] = {
         0.0f,  0.75f, 0.0f,
        -0.75f, -0.75f, 0.0f,
         0.75f, -0.75f, 0.0f,
    };
    static const float colors[] = {
        1.0f, 0.0f, 0.0f, 1.0f,
        0.0f, 1.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f, 1.0f,
    };

    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glVertexPointer(3, GL_FLOAT, 0, verts);
    glColorPointer(4, GL_FLOAT, 0, colors);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    eglSwapBuffers(dpy, surf);

    uint8_t pixels[64 * 64 * 4];
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels);

    int nonzero = 0;
    for (int i = 0; i < W * H; i++) {
        if (pixels[i * 4 + 0] || pixels[i * 4 + 1] || pixels[i * 4 + 2]) {
            nonzero++;
        }
    }
    int c = ((H / 2) * W + (W / 2)) * 4;
    printf("gl_smoke: EGL %d.%d, nonzero=%d, center RGBA=(%u, %u, %u, %u)\n",
           major, minor, nonzero,
           pixels[c + 0], pixels[c + 1], pixels[c + 2], pixels[c + 3]);

    eglDestroyContext(dpy, ctx);
    eglDestroySurface(dpy, surf);
    eglTerminate(dpy);

    if (nonzero < 100) {
        fprintf(stderr, "gl_smoke: expected rendered triangle pixels, got %d\n", nonzero);
        return 1;
    }
    return 0;
}
