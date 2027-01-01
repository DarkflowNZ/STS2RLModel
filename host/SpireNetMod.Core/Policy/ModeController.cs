namespace SpireNetMod.Core.Policy;

public enum SpireNetMode
{
    Off = 0,
    Advisor = 1,
    AutoPlay = 2,
}

public sealed class ModeController
{
    private volatile int _mode = (int)SpireNetMode.Off;
    private volatile bool _isPaused;

    public SpireNetMode Mode => (SpireNetMode)_mode;
    public bool IsPaused => _isPaused;

    public bool CanAdvise => Mode == SpireNetMode.Advisor || Mode == SpireNetMode.AutoPlay;
    public bool CanAutoAct => Mode == SpireNetMode.AutoPlay && !_isPaused;

    public void SetMode(SpireNetMode mode)
    {
        _mode = (int)mode;
        if (mode != SpireNetMode.AutoPlay)
        {
            _isPaused = false;
        }
    }

    public void TogglePause()
    {
        if (Mode == SpireNetMode.AutoPlay)
        {
            _isPaused = !_isPaused;
        }
    }

    public void Pause()
    {
        _isPaused = true;
    }

    public void Resume()
    {
        _isPaused = false;
    }
}
