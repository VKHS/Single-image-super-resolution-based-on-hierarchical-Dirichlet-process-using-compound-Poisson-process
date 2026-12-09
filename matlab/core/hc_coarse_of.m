function C = hc_coarse_of(F, h, s)
%HC_COARSE_OF Coarse image of F: its LL sub-band divided by s.
C = full(hc_analysis_matrix(h, size(F, 1), s) * F * hc_analysis_matrix(h, size(F, 2), s)') / s;
end
