namespace SpireNetMod.Core.Policy;

public enum MapVoteMode
{
    FollowHost = 0,
    Independent = 1,
}

public static class MapVoteResolver
{
    public static bool ShouldWaitForHost(MapVoteMode mode, bool hostHasVoted)
    {
        return mode == MapVoteMode.FollowHost && !hostHasVoted;
    }

    public static bool TryResolveForcedAction(MapVoteMode mode, int hostVotedActionIndex, out int forcedActionIndex)
    {
        if (mode == MapVoteMode.FollowHost && hostVotedActionIndex >= 0)
        {
            forcedActionIndex = hostVotedActionIndex;
            return true;
        }
        forcedActionIndex = -1;
        return false;
    }
}
