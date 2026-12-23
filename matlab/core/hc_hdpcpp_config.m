function cfg = hc_hdpcpp_config(varargin)
%HC_HDPCPP_CONFIG Hyper-parameters of the intra-scale HDP-CPP (HDPCPPConfig of hdpcpp.py).
%   duration: 'poisson' (HDP-CPP), 'geometric' (HDP-HMM) or 'negbin' (steps 1 + NB(r, p), mean 1 + lambda;
%   r = 1 geometric, r -> inf Poisson); nb_learn_shape samples r_k from nb_shape_grid with p_k integrated out.
%   exact_hyper: exact update of the concentrations (docs/11, Theorem 11); false: the update of release 1.0.
cfg = struct('K', 12, 'alpha', 1, 'gamma', 1, 'm0', 0.5, 'k0', 1e-3, 'a0', 2, 'b0', 4e-4, ...
             'a_lam', 1, 'b_lam', 0.5, 'duration', 'poisson', 'nb_shape', 4, 'nb_learn_shape', false, ...
             'nb_shape_grid', [1 2 3 4 6 8 12 16 24 32 48 64], 'resample_hyper', true, 'exact_hyper', true);
for i = 1:2:numel(varargin)
    cfg.(varargin{i}) = varargin{i + 1};
end
end
