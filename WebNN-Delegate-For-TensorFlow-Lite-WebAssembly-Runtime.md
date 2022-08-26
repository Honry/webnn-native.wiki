## Introduction
WebNN delegate is a new [TensorFlow Lite Delegate](https://www.tensorflow.org/lite/performance/delegates) based on [Web Neural Network API](https://www.w3.org/TR/webnn/) (WebNN), a W3C specification for constructing and executing computational graphs of neural networks. It would enable hardware acceleration of TensorFlow Lite WebAssembly runtime by leveraging on-device accelerators such as the GPU and DSP-based AI accelerators when running in Web browsers and JavaScript runtime (e.g. Node.js).

This document mainly introduces how to build and run WebNN delegate in TensorFlow Native, Web browsers and Node.js.


## WebNN Delegate in TensorFlow Native

### Install Dependencies
1. Build WebNN-native with OpenVINO backend by following the [build instructions](https://github.com/webmachinelearning/webnn-native#build-and-run). WebNN delegate should support any backend of WebNN-native, we use OpenVINO backend as example in this document. The current version of WebNN delegate is based on latest WebNN-native with PR [context-based compute graph](https://github.com/webmachinelearning/webnn-native/pull/281).
2. Setup WebNN native environment variable: `WEBNN_NATIVE_DIR=<path_to_WebNN-native>`.
> **Note:** On Windows, you should also give the path via `/` like `set WEBNN_NATIVE_DIR=C:/xxx/webnn-native` and `set PATH=<path_to_WebNN- 
native>\out\Release;%PATH%`, this time set it with `\`. Without this step, you may encounter error `missing inference_engine_c_api.lib`
3. Install OpenVINO toolkit: Follow the [instructions here](https://docs.openvino.ai/2021.4/get_started.html) to install OpenVINO 2021.4 on [Linux (x64)](https://registrationcenter-download.intel.com/akdlm/irc_nas/18319/l_openvino_toolkit_p_2021.4.752.tgz) or [Windows (x64)](https://registrationcenter-download.intel.com/akdlm/irc_nas/18320/w_openvino_toolkit_p_2021.4.752.exe).
On Windows, if you choose to use [permanent solution](https://www.intel.com/content/www/us/en/support/articles/000033440/software/development-software.html) you need to set `PATH=<webnn_libs_path>;%PATH%`, where webnn_libs_path is the local directory of [WebNN libs path](https://github.com/tensorflow/sig-tfjs/tree/main/webnn-tflite-delegate/cc_lib/win32_x64). Since it has some same files with `<path_to_WebNN-native>\out\Release` of the previous section, please make sure to insert the path on top of it.
4. Install bazel-5.1.1 by following the [Installing Bazel](https://docs.bazel.build/versions/main/install.html).
5. (Optional) Install JDK from [Java Downloads](https://www.oracle.com/java/technologies/downloads/#java11) specific for running unit tests.
6. (Linux only) Follow [setup for Linux](https://www.tensorflow.org/install/source#setup_for_linux_and_macos) to install Python and the TensorFlow package dependencies.
7. (Windows only) Follow [setup for windows](https://www.tensorflow.org/install/source_windows#setup_for_windows) to install  Python and the TensorFlow package dependencies, MSYS2 and Visual C++ Build Tools 2019.

### Build

1. Get the code:

```bash
git clone https://github.com/huningxin/tensorflow.git
cd tensorflow
```

2. Switch to `webnn_delegate_0.2.0` branch

```bash
git checkout webnn_delegate_0.2.0
```
3. Run `./configure` for Linux or `python .\configure.py` for windows , which needs specify python3 path and the other options can be left with default settings.

4. Build the WebNN delegate:

```bash
# Windows
bazel build -c opt --linkopt="/FORCE:MULTIPLE" //tensorflow/lite/delegates/webnn:webnn_external_delegate_obj --verbose_failures
```
It will generate WebNN external delegate dll file at: `bazel-bin\tensorflow\lite\delegates\webnn\webnn_external_delegate_obj.dll`.
```bash
# Linux
bazel build -c opt //tensorflow/lite/delegates/webnn:webnn_external_delegate_obj --verbose_failures
```
It will generate file `bazel-bin/tensorflow/lite/delegates/webnn/libwebnn_external_delegate_obj.so`.

### Benchmark

1. Build the TensorFlow Lite benchmark tool:

```bash
bazel build -c opt tensorflow/lite/tools/benchmark:benchmark_model
```
2. Following instructions to setup OpenVINO environment for [Linux](https://docs.openvino.ai/2021.4/openvino_docs_install_guides_installing_openvino_linux.html#step-3-configure-the-environment) or [Windows](https://docs.openvino.ai/2021.4/openvino_docs_install_guides_installing_openvino_windows.html#step-3-configure-the-environment).

3. Run benchmark for a TFLite model:
```bash
# Linux
bazel-bin/tensorflow/lite/tools/benchmark/benchmark_model --graph=<path_to_your_model> \
--external_delegate_path=bazel-bin/tensorflow/lite/delegates/webnn/libwebnn_external_delegate_obj.so
```

```bash
# Windows
bazel-bin\tensorflow\lite\tools\benchmark\benchmark_model.exe --graph=<path_to_your_model> --external_delegate_path=bazel-bin\tensorflow\lite\delegates\webnn\webnn_external_delegate_obj.dll
```
There are two useful flags: 
* `--num_runs=<num_to_run>`: run at least given number iterations.
* `--external_delegate_options='webnn_device:0'`: specific for choose WebNN supported device options (0:Default, 1:GPU and 2:CPU).

The output will be like

```bash
WebNN delegate: WebNN device set to 0.
INFO: Created TensorFlow Lite WebNN delegate for device Default and power Default.
Explicitly applied EXTERNAL delegate, and the model graph will be completely executed by the delegate.
The input model file size (MB): 13.9898
Initialized session in 552.93ms.
Running benchmark for at least 1 iterations and at least 0.5 seconds but terminate if exceeding 150 seconds.
count=200 first=7338 curr=2876 min=1850 max=7338 avg=2460.38 std=623

Running benchmark for at least 50 iterations and at least 1 seconds but terminate if exceeding 150 seconds.
count=398 first=3377 curr=2978 min=1853 max=4880 avg=2462.67 std=474

Inference timings in us: Init: 552930, First inference: 7338, Warmup (avg): 2460.38, Inference (avg): 2462.67

```

You can test without the `external_delegate_path` flag to compare the performance with default XNNPACK delegate.

### Unit Tests

Used for testing WebNN delegate supported ops. Currently covers 20 ops.

1. Run command

```bash
bazel test --build_tests_only --test_output=all //tensorflow/lite/delegates/webnn:all
```

The unit test is based on Google test, so you can add related test args by`--test_args` flag like:

```bash
bazel test --build_tests_only --test_output=all --test_arg=--gtest_filter="*Relu*" //tensorflow/lite/delegates/webnn:all
```

It will generate the result like

```bash
Executed 20 out of 20 tests: 19 tests pass and 1 fails locally.
INFO: Build completed, 1 test FAILED
```
The failed test will be fixed after the WebNN-native PR is merged.
If you don't choose the [permanent solution](https://www.intel.com/content/www/us/en/support/articles/000033440/software/development-software.html) on Windows, please run command
```
bazel build --build_tests_only //tensorflow/lite/delegates/webnn:all
cd bazel-bin\tensorflow\lite\delegates\webnn
for /r %i in (*test.exe) do (%i)
```

## WebNN Delegate in Node.js

We have published the WebNN external delegate for [tfjs-tflite-node](https://www.npmjs.com/package/tfjs-tflite-node) to npm, named **[webnn-tflite-delegate](https://www.npmjs.com/package/webnn-tflite-delegate)**, so you can following the [README.md](https://github.com/tensorflow/sig-tfjs/blob/main/webnn-tflite-delegate/README.md) file to use `webnn-tflite-delegate` directly, which is based on an old version of WebNN-native with OpenVINO backend. Otherwise, you can follow steps below to build a customized version locally.

1. Get the code:
```
git clone https://github.com/tensorflow/sig-tfjs/
cd webnn-tflite-delegate
```
2. Following [WebNN Delegate in TensorFlow Native section](#webnn-delegate-in-tensorflow-native) to get generated WebNN delegate libs and required WebNN-native libs then copy them to corresponding folders listed as follows:
```
#Linux
cp <path_to_tensorflow_dir>/bazel-bin/tensorflow/lite/delegates/webnn/libwebnn_external_delegate_obj.so cc_lib/linux_x64/webnn_external_delegate_obj.so
cp <path_to_webnn_native>/out/Release/libngraph_c_api.so cc_lib/linux_x64/
cp <path_to_webnn_native>/out/Release/libwebnn_native.so cc_lib/linux_x64/
cp <path_to_webnn_native>/out/Release/libwebnn_proc.so cc_lib/linux_x64/
```

```
#Window
copy <path_to_tensorflow_dir>\bazel-bin\tensorflow\lite\delegates\webnn\webnn_external_delegate_obj.dll cc_lib\win32_x64\
copy <path_to_webnn_native>\out\Release\ngraph_c_api.dll cc_lib\win32_x64\
copy <path_to_webnn_native>\out\Release\webnn_native.dll cc_lib\win32_x64\
copy <path_to_webnn_native>\out\Release\webnn_proc.dll cc_lib\win32_x64\
```

3. Run the integration tests to verify the WebNN Delegate is working:
```bash
# In webnn-tflite-delegate/
npx yarn
npx yarn test-integration
```
You should see an output like this:
```bash
WebNN delegate: WebNN device set to 0.
INFO: Created TensorFlow Lite WebNN delegate for device Default and power Default.

============================
Hi there 👋. Looks like you are running TensorFlow.js in Node.js. To speed things up dramatically, install our node backend, which binds to TensorFlow C++, by running npm i @tensorflow/tfjs-node, or npm i @tensorflow/tfjs-node-gpu if you have CUDA. Then call require('@tensorflow/tfjs-node'); (-gpu suffix for CUDA) at the start of your program. Visit https://github.com/tensorflow/tfjs-node for more details.
============================
label: wine bottle
score:  0.934505045413971
.


1 spec, 0 failures
Finished in 0.446 seconds
Randomized with seed 58441 (jasmine --random=true --seed=58441)
Done in 8.07s.
```
If the OpenVINO toolkit environment is not set correctly, you may see an output like this:
```powershell
# On Windows
error Command failed with exit code 3221225477.
```
or
```shell
# On Linux
SIGSEGV (exit code 139)
```
Make sure you configure the environment variables of your shell as described in the installation instructions for [Linux](https://docs.openvino.ai/latest/openvino_docs_install_guides_installing_openvino_linux.html#step-3-configure-the-environment) or [Windows](https://docs.openvino.ai/latest/openvino_docs_install_guides_installing_openvino_windows.html#step-2-configure-the-environment) ( [permanent solution](https://www.intel.com/content/www/us/en/support/articles/000033440/software/development-software.html)), or by running the setupvars.sh (Linux) or setupvars.bat (Windows) command located in the [webnn-tflite-delegate](https://github.com/tensorflow/sig-tfjs/tree/main/webnn-tflite-delegate) directory.

Now you are able to use this local built `webnn-tflite-delegate` package to start your own project.

## WebNN Delegate in Web Browsers

Currently we support two mechanisms for WebNN Delegate in Web browsers:
* Integration mode: Compile WebNN delegate into TensorFlow Lite Web runtime.
* External delegate mode: Compile WebNN delegate and TensorFlow Lite Web runtime separately, leverage Emscripten's [Dynamical Linking](https://emscripten.org/docs/compiling/Dynamic-Linking.html?highlight=dlopen#dynamic-linking) machanism.

### Integration Mode

We utilize a fork of the [tflite-support](https://github.com/tensorflow/tflite-support) a fork of the [tflite-support](https://github.com/tensorflow/tflite-support) repo, with the addition of the `tflite_model_runner` related code to build WebNN delegate integrated TFLite Web runtime using bazel and emsdk. Check the [`README.md`](https://github.com/huningxin/tflite-support/blob/webnn_delegate_0.2.0/README.md) file for more details.

#### Install dependencies
1. Install bazel-5.1.1 by following the [Installing Bazel](https://docs.bazel.build/versions/main/install.html).
2. Get the code with
```
git clone https://github.com/huningxin/tflite-support
cd tflite-support
git checkout webnn_delegate_0.2.0
```
3. Goto the `tensorflow_lite_support/web/tflite_model_runner/demo` folder then execute `yarn` to install other dependencies. This step may require `sudo` privilege to install the dependencies for OpenVINO.

#### Build TFLite Web Runtime
Run command `yarn build`, this would generate following `js` and `wasm` files in `dist` folder.
* tflite_model_runner_cc.js
* tflite_model_runner_cc_simd.js
* tflite_model_runner_cc_simd.wasm
* tflite_model_runner_cc_threaded_simd.js
* tflite_model_runner_cc_threaded_simd.wasm
* tflite_model_runner_cc_threaded_simd.worker.js
* tflite_model_runner_cc.wasm

`yarn build` runs [build.sh](https://github.com/huningxin/tflite-support/blob/webnn_delegate_0.2.0/tensorflow_lite_support/web/tflite_model_runner/demo/build.sh) where you can see how the `bazel build` command is used and how to extract the output files.

**Note:** Please rerun `yarn build` if its first time run fails, and if you encounter errors about missing files, please run `bazel clean --expunge` before next build.


#### Demo on Web Browsers
The demo code is [here](https://github.com/huningxin/tflite-support/tree/webnn_delegate_0.2.0/tensorflow_lite_support/web/tflite_model_runner/demo). 

Run `yarn start` to start the demo locally. It creates a model runner instance with the MobilenetV2 model and classfies an image. See the [script.js](https://github.com/huningxin/tflite-support/blob/webnn_delegate_0.2.0/tensorflow_lite_support/web/tflite_model_runner/demo/src/script.js) file for details about how things are used from the JS side.

Since this build configuration is for SIMD + multi-threading, please make sure Chrome has these two features [turned on](https://drive.google.com/file/d/13hqGwBOTJFoqMQVUAn_tiYp-uqQN_NUq/view?usp=sharing) from chrome://flags.

The demo on browsers utilizes[`webnn-polyfill`](https://github.com/webmachinelearning/webnn-polyfill) for WebNN implementation since which haven't been implemented in Chrome. To upgrade the `webnn-polyfill`, Following this [`guide`](https://github.com/webmachinelearning/webnn-polyfill) to build `webnn-polyfill` locally then copies corresponding output files from `webnn-polyfill/dist` folder to [`tflite-support/tensorflow_lite_support/web/tflite_model_runner/demo/deps/webnn-polyfill`](https://github.com/huningxin/tflite-support/tree/webnn_delegate_0.2.0/tensorflow_lite_support/web/tflite_model_runner/demo/deps/webnn-polyfill) folder.

#### Demo on Electron.js

Run `yarn run electron` to start the demo in Electron.js. You can also run `yarn run electron-packager` to build an electron.js app of this demo.

The electron environment utilizes WebNN-native [node addon](https://github.com/webmachinelearning/webnn-native/tree/main/node). To update the addon, please build the addon and copy the `*.so` files in `webnn-native\node\build` and `webnn_node.node` in `webnn-native\node\build\Release` to `tflite-support\tensorflow_lite_support\web\tflite_model_runner\demo\deps\webnn-native\node\build\Release`.

#### How to Upgrade TFLite Web Runtime

Building WebNN delegate integrated TFLite Web Runtime depends on following repos:
* A fork of TensorFlow repo with WebNN delegate support: https://github.com/huningxin/tensorflow/tree/webnn_delegate_0.2.0
* A fork of Emscripten with WebNN delegate support: https://github.com/huningxin/emscripten/tree/webnn_3.1.4_tflite_support

In this fork of [tflite-support](https://github.com/huningxin/tflite-support/tree/webnn_delegate_0.2.0) repo, it fetches the same versions of TensorFlow and Emscripten repos as listed above, which is defined in the [WORKSPACE](https://github.com/huningxin/tflite-support/blob/webnn_delegate_0.2.0/WORKSPACE) file, then it applies patches of WebNN delegate support for TensorFlow and Emscripten during building. These patches are located at [`third_party`](https://github.com/huningxin/tflite-support/tree/webnn_delegate_0.2.0/third_party) folder.
* `tensorflow_lite_webnn_delegate.patch`: the WebNN delegate implementation.
* `emscripten_webnn_support.patch`: WebNN support of Emscripten.

1. Once WebNN delegate changes, we need to update these two patches. 
* `tensorflow_lite_webnn_delegate.patch`: The current version is
 based on branch [webnn_delegate_0.2.0](https://github.com/huningxin/tensorflow/tree/webnn_delegate_0.2.0). To generate a new patch, goto this repo, delete the lines below `tf_workspace0()` in [WORKSPACE](https://github.com/huningxin/tensorflow/blob/webnn_delegate_0.2.0/WORKSPACE) and all `"@webnn_native_project//:webnn-native",` in [BUILD](https://github.com/huningxin/tensorflow/blob/webnn_delegate_0.2.0/tensorflow/lite/delegates/webnn/BUILD), then create a commit. Generate a new patch file by running:
```
git diff 314479be97046e0db0ff7662b1fbdb17af2ef4b... > tensorflow_lite_webnn_delegate.patch
```
* `emscripten_webnn_support.patch`: The current version is based on branch [webnn_3.1.4_tflite_support](https://github.com/huningxin/emscripten/tree/webnn_3.1.4_tflite_support). Goto this repo then generate a new patch file by running:
```
git diff 14cd48e6ead13b02a79f47d... > emscripten_webnn_support.patch
```

2. Replace the update patches files in `tflite-support/third_party`, run `yarn build` to rebuild the TFLite Web runtime.

### External Delegate Mode
**TBD**