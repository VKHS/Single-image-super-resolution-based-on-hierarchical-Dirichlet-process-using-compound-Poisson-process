function cfg = hc_hdpcpp_config(varargin)
%HC_HDPCPP_CONFIG Hyper-parameters of the intra-scale HDP-CPP (HDPCPPConfig of hdpcpp.py).
cfg = struct('K', 12, 'alpha', 1, 'gamma', 1, 'm0', 0.5, 'k0', 1e-3, 'a0', 2, 'b0', 4e-4, ...
             'a_lam', 1, 'b_lam', 0.5, 'duration', 'poisson', 'resample_hyper', true);
for i = 1:2:numel(varargin)
    cfg.(varargin{i}) = varargin{i + 1};
end
end
