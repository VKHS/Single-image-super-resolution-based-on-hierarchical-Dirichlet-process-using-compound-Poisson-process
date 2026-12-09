%DEMO_TRAIN Train an HDP-CPP model in MATLAB on the T91 image bank (data/external/T91, see fetch_data.py).
%   Set the budget below; the bundled models use 8000 sweeps per pair (python/scripts/train_models.py).
setup_paths;
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
scale = 2; degradation = 'ideal'; J = 28; sweeps = 500;
files = dir(fullfile(root, 'data', 'external', 'T91', '*.bmp'));
if isempty(files), error('run python/scripts/fetch_data.py first'); end
names = {files.name};
stem = regexprep(names, '\d+', '');
num = cellfun(@(s) str2double(regexp(s, '\d+', 'match', 'once')), names);
[~, order] = sortrows([cellfun(@numel, stem(:)) num(:)]);   % t1..t66 before tt1..tt27
names = names(order);
idx = unique(round(linspace(1, numel(names), J)));
pairs = cell(numel(idx), 2);
for i = 1:numel(idx)
    Y = hc_quantize(hc_rgb2y(imread(fullfile(files(1).folder, names{idx(i)}))));
    Y = hc_modcrop(Y, scale ^ 2);
    pairs{i, 2} = Y; pairs{i, 1} = hc_degrade(Y, scale, degradation);
end
opts.filter = struct('sweeps_per_pair', sweeps);
opts.interscale = hc_interscale_config('n_per_relation', 60000, 'sweeps', 60, 'burn_in', 30);
t0 = tic;
model = hc_train(pairs, scale, opts);
fprintf('trained in %.0f s; learned coefficients %s\n', toc(t0), mat2str((model.spec.D * model.c / sqrt(scale))', 4));
save(fullfile(tempdir, sprintf('hdpcpp_%s_x%d_matlab.mat', degradation, scale)), '-struct', 'model');
