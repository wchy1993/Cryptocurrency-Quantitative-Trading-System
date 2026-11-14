#import <AppKit/AppKit.h>
#include <Python.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Run Python in the application process so Launch Services can keep the Tk
// window associated with the Dock application.
int main(int argc, char *argv[]) {
    char *python_path = NULL;
    char *script_path = NULL;
    @autoreleasepool {
        NSString *bundle = [[NSBundle mainBundle] bundlePath];
        NSString *project = [[bundle stringByDeletingLastPathComponent]
            stringByStandardizingPath];
        NSString *runtime = [project stringByAppendingPathComponent:@".runtime/conda"];
        NSString *python = [runtime stringByAppendingPathComponent:@"bin/python"];
        NSString *script = [project stringByAppendingPathComponent:@"freqtrade_gui.py"];
        if (![[NSFileManager defaultManager] isExecutableFileAtPath:python] ||
            ![[NSFileManager defaultManager] fileExistsAtPath:script]) {
            fprintf(stderr, "GUI runtime or script missing in %s\n",
                    [project fileSystemRepresentation]);
            return 1;
        }
        if (chdir([project fileSystemRepresentation]) != 0) {
            perror("Cannot enter GUI project directory");
            return 1;
        }
        setenv("PYTHONHOME", [runtime fileSystemRepresentation], 1);
        setenv("PYTHONUNBUFFERED", "1", 1);
        python_path = strdup([python fileSystemRepresentation]);
        script_path = strdup([script fileSystemRepresentation]);
    }
    char **python_argv = calloc((size_t)argc + 2, sizeof(char *));
    if (python_path == NULL || script_path == NULL || python_argv == NULL) {
        perror("Cannot allocate Python arguments");
        free(python_path);
        free(script_path);
        free(python_argv);
        return 1;
    }
    python_argv[0] = python_path;
    python_argv[1] = script_path;
    for (int i = 1; i < argc; ++i) {
        python_argv[i + 1] = argv[i];
    }
    int result = Py_BytesMain(argc + 1, python_argv);
    free(python_path);
    free(script_path);
    free(python_argv);
    return result;
}
