function h = hc_half_to_full(spec, c)
%HC_HALF_TO_FULL Symmetric full filter from the half filter (centre outwards).
c = c(:)';
if spec.odd
    h = [fliplr(c(2:end)), c];
else
    h = [fliplr(c), c];
end
end
