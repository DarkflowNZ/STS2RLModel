namespace SpireNetMod.Core.Policy;

public enum SpireNetMode
{
    Off = 0,
    Advisor = 1,
    AutoPlay = 2,
}

public sealed class ModeController
{
    public SpireNetMode Mode { get; private set; } = SpireNetMode.Off;
    public bool IsPaused { get; private set; }

    public bool CanAdvise => Mode == SpireNetMode.Advisor || Mode == SpireNetMode.AutoPlay;
    public bool CanAutoAct => Mode == SpireNetMode.AutoPlay && !IsPaused;

    public void SetMode(SpireNetMode mode)
    {
        Mode = mode;
        if (mode != SpireNetMode.AutoPlay)
        {
            IsPaused = false;
        }
    }

    public void TogglePause()
    {
        if (Mode == SpireNetMode.AutoPlay)
        {
            IsPaused = !IsPaused;
        }
    }

    public void Pause()
    {
        IsPaused = true;
    }

    public void Resume()
    {
        IsPaused = false;
    }
}
