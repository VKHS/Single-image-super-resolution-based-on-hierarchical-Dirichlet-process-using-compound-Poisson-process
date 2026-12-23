function cfg = hc_interscale_config(varargin)
%HC_INTERSCALE_CONFIG Hyper-parameters of the inter-scale HDP mixture (InterscaleConfig of interscale.py).
cfg = struct('K', 32, 'patch', 5, 'eps', 4, 'n_per_relation', 200000, 'relations', {{'10', '21'}}, ...
             'sweeps', 120, 'burn_in', 60, 'keep', 4, 'cg_iters', 20, 'alpha', 1, 'gamma', 1, ...
             'lam0', 1, 'c0', 2, 'd0', 0.02, 'kf0', 0.01, 'af0', 2, 'bf0', 0.5, 'exact_hyper', true);
for i = 1:2:numel(varargin)
    cfg.(varargin{i}) = varargin{i + 1};
end
end
