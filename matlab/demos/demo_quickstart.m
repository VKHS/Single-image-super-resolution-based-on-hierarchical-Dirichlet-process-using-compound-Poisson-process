%DEMO_QUICKSTART Up-scale a test image x2 with the bundled HDP-CPP model and compare with bicubic.
setup_paths;
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
model = hc_load_model(fullfile(root, 'models', 'hdpcpp_ideal_x2.mat'));
Y = double(imread(fullfile(root, 'data', 'test_images', 'camera.png')));
[X, Y] = hc_lr_hr(Y, 2, 'ideal');                 % ideal LPF at pi/2, decimation, 8 bits
t0 = tic;
[out, rho] = hc_upscale(model, X);
dt = toc(t0);
out = hc_quantize(out);
fprintf('camera x2 (ideal degradation)\n');
fprintf('  bicubic           %.3f dB\n', hc_psnr(Y, hc_quantize(hc_imresize(X, 2)), 2));
fprintf('  ideal (DCT)       %.3f dB\n', hc_psnr(Y, hc_quantize(hc_ideal_upsample(X, 2)), 2));
fprintf('  Daub-8 start      %.3f dB\n', hc_psnr(Y, hc_quantize(hc_wzp(X, hc_half_to_full(model.spec, hc_daub8_start(model.spec)), 2)), 2));
fprintf('  HDP-CPP           %.3f dB  SSIM %.4f  (%.2f s, rho = %s)\n', hc_psnr(Y, out, 2), hc_ssim(Y, out, 2), dt, mat2str(rho', 3));
imwrite(uint8(out), fullfile(tempdir, 'camera_x2_hdpcpp.png'));
fprintf('  wrote %s\n', fullfile(tempdir, 'camera_x2_hdpcpp.png'));
