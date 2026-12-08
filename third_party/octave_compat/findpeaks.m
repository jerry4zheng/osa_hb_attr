function [pks, locs] = findpeaks(y)
% Minimal MATLAB-compatibility wrapper around GNU Octave's official signal::findpeaks.
% GNU Octave's signal package rejects negative vectors in findpeaks(y) by design
% (all releases, including signal 1.4.5+), whereas MATLAB's findpeaks(-SpO2avgfilt)
% accepts signed vectors (calcHB.m line 168). This wrapper shifts negative vectors
% upward by a constant offset, delegates to Octave's official signal::findpeaks
% via a cached function handle, and subtracts the exact same offset from returned
% peak heights. Upstream calcHB.m remains 100% unmodified.
  persistent sig_findpeaks;
  if isempty(sig_findpeaks)
    orig_path = path();
    this_dir = fileparts(mfilename('fullpath'));
    rmpath(this_dir);
    unwind_protect
      sig_findpeaks = @findpeaks;
    unwind_protect_cleanup
      path(orig_path);
    end_unwind_protect
  end
  y_col = y(:);
  min_v = min(y_col);
  if isfinite(min_v) && min_v <= 0
    shift = -min_v + 1.0;
  else
    shift = 0.0;
  end
  [pks, locs] = sig_findpeaks(y_col + shift);
  pks = pks - shift;
  if isrow(y)
    pks = pks.';
    locs = locs.';
  end
end
