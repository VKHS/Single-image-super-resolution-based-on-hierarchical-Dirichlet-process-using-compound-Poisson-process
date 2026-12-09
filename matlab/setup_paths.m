function setup_paths()
%SETUP_PATHS Add the MATLAB implementation of the HDP-CPP method to the path.
%   Base MATLAB (R2016b or newer) or GNU Octave 6+; no toolbox is needed.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'core'), fullfile(root, 'demos'), fullfile(root, 'tests'));
end
