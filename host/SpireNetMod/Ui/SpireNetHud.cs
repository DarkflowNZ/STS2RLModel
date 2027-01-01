using System;
using System.IO;
using System.Threading;
using Godot;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Nodes;
using SpireNetMod.Core.Policy;
using SpireNetMod.Multiplayer;
using SpireNetMod.Runtime;

namespace SpireNetMod.Ui;

internal sealed class SpireNetHud
{
    private const string LogPrefix = "[SpireNetMod.Hud]";
    private static SpireNetHud? _instance;

    private static readonly Color BgPanel = new(0.08f, 0.10f, 0.14f, 0.90f);
    private static readonly Color BgHeader = new(0.12f, 0.15f, 0.21f, 0.95f);
    private static readonly Color Accent = new(0.24f, 0.62f, 0.95f, 1.0f);
    private static readonly Color TextPrimary = new(0.92f, 0.95f, 0.98f, 1.0f);
    private static readonly Color TextMuted = new(0.65f, 0.72f, 0.80f, 1.0f);
    private static readonly Color EdgeColor = new(0.25f, 0.30f, 0.38f, 0.85f);

    private CanvasLayer? _layer;
    private PanelContainer? _panel;
    private Button? _edgeTab;
    private Button? _btnOff;
    private Button? _btnAdvisor;
    private Button? _btnAuto;
    private Button? _btnPause;
    private CheckBox? _turboCheck;
    private CheckBox? _highlightsCheck;
    private CheckBox? _recordCheck;
    private CheckBox? _perfCheck;
    private StyleBoxFlat? _modeActiveBox;
    private StyleBoxFlat? _modeInactiveBox;
    private SpireNetMode? _renderedMode;
    private int _renderedCoopCount = -1;
    private MapVoteMode? _renderedMapVote;
    private string[] _renderedCoopChars = Array.Empty<string>();
    private string _renderedActiveManifest = "";
    private OptionButton? _modelSelect;
    private Button? _reloadModelsBtn;
    private string[] _renderedModels = Array.Empty<string>();
    private Label? _metricsLabel;
    private Label[] _topLabels = Array.Empty<Label>();
    private Label? _statusLabel;
    private Button? _coopToggleBtn;
    private VBoxContainer? _coopDrawer;
    private OptionButton? _botCountSelect;
    private HBoxContainer[] _botCharRows = Array.Empty<HBoxContainer>();
    private OptionButton[] _botCharSelects = Array.Empty<OptionButton>();
    private OptionButton? _mapVoteSelect;
    private Button? _syncLobbyBtn;
    private Label[] _botStatusLabels = Array.Empty<Label>();
    private bool _coopExpanded;
    private bool _syncingCoopUi;
    private SceneTree? _tree;
    private double _coopPollTimer;

    private bool _dragging;
    private Vector2 _dragOffset;
    private bool _f8Down;
    private bool _f9Down;
    private int _refreshScheduled;
    private bool _syncingModelList;

    public static void Install()
    {
        if (_instance != null)
        {
            return;
        }
        _instance = new SpireNetHud();
        SpireNetRuntime.Instance.Changed += _instance.OnRuntimeChanged;
        _instance.TryBuildOrRetry();
    }

    public static void Uninstall()
    {
        var inst = Interlocked.Exchange(ref _instance, null);
        if (inst == null)
        {
            return;
        }
        SpireNetRuntime.Instance.Changed -= inst.OnRuntimeChanged;
        if (GameThread.IsCurrentThread)
        {
            inst.TearDown();
        }
        else
        {
            _ = GameThread.InvokeAsync(inst.TearDown);
        }
    }

    private void TryBuildOrRetry()
    {
        var game = NGame.Instance;
        if (game == null || !GodotObject.IsInstanceValid(game))
        {
            _ = RetryLaterAsync();
            return;
        }

        Build(game);
        Refresh();
    }

    private async System.Threading.Tasks.Task RetryLaterAsync()
    {
        for (var i = 0; i < 60; i++)
        {
            await GameThread.WaitForNextFrameAsync();
            if (_instance != this)
            {
                return;
            }
            var game = NGame.Instance;
            if (game != null && GodotObject.IsInstanceValid(game))
            {
                Build(game);
                Refresh();
                return;
            }
        }
        Log.Warn($"{LogPrefix} Timed out waiting for NGame.Instance.");
    }

    private void Build(NGame game)
    {
        if (_layer != null && GodotObject.IsInstanceValid(_layer))
        {
            return;
        }

        _tree = game.GetTree();
        if (_tree != null)
        {
            _tree.ProcessFrame += OnProcessFrame;
        }

        _modeActiveBox = MakeBox(Accent, Accent, 1, 4, 3);
        _modeInactiveBox = MakeBox(BgHeader, EdgeColor, 1, 4, 3);
        _renderedMode = null;
        _renderedCoopCount = -1;
        _renderedMapVote = null;
        _renderedCoopChars = Array.Empty<string>();
        _renderedActiveManifest = "";

        _layer = new CanvasLayer
        {
            Name = "SpireNetHudLayer",
            Layer = 100,
        };
        game.AddChild(_layer);

        _panel = new PanelContainer
        {
            Name = "SpireNetPanel",
            CustomMinimumSize = new Vector2(276, 0),
        };
        _panel.AddThemeStyleboxOverride("panel", MakeBox(BgPanel, EdgeColor, 1, 8, 8));
        var vpSize = game.GetViewportRect().Size;
        _panel.Position = new Vector2(Math.Max(16, vpSize.X - 296), 72);
        _layer.AddChild(_panel);

        var root = new VBoxContainer();
        root.AddThemeConstantOverride("separation", 6);
        _panel.AddChild(root);

        var header = new PanelContainer();
        header.AddThemeStyleboxOverride("panel", MakeBox(BgHeader, EdgeColor, 0, 6, 4));
        header.GuiInput += OnHeaderInput;
        root.AddChild(header);

        var headerRow = new HBoxContainer();
        header.AddChild(headerRow);

        var title = new Label
        {
            Text = "SpireNet",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        title.AddThemeColorOverride("font_color", TextPrimary);
        title.AddThemeFontSizeOverride("font_size", 14);
        headerRow.AddChild(title);

        var hideBtn = new Button
        {
            Text = "F9",
            TooltipText = "Hide/Show HUD (F9)",
            Flat = true,
        };
        hideBtn.Pressed += ToggleVisibility;
        headerRow.AddChild(hideBtn);

        var modeRow = new HBoxContainer();
        modeRow.AddThemeConstantOverride("separation", 4);
        root.AddChild(modeRow);

        _btnOff = MakeModeButton("Off", SpireNetMode.Off);
        _btnAdvisor = MakeModeButton("Advisor", SpireNetMode.Advisor);
        _btnAuto = MakeModeButton("Auto", SpireNetMode.AutoPlay);
        modeRow.AddChild(_btnOff);
        modeRow.AddChild(_btnAdvisor);
        modeRow.AddChild(_btnAuto);

        var ctrlRow = new HBoxContainer();
        ctrlRow.AddThemeConstantOverride("separation", 8);
        root.AddChild(ctrlRow);

        _btnPause = new Button
        {
            Text = "Pause (F8)",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _btnPause.Pressed += () => SpireNetRuntime.Instance.TogglePause();
        ctrlRow.AddChild(_btnPause);

        var toggleRow = new HBoxContainer();
        toggleRow.AddThemeConstantOverride("separation", 8);
        root.AddChild(toggleRow);

        _turboCheck = new CheckBox
        {
            Text = "Turbo",
        };
        _turboCheck.Toggled += pressed => SpireNetRuntime.Instance.SetTurbo(pressed);
        toggleRow.AddChild(_turboCheck);

        _highlightsCheck = new CheckBox
        {
            Text = "HL",
            TooltipText = "Show Advisor highlights",
        };
        _highlightsCheck.Toggled += pressed => SpireNetRuntime.Instance.SetShowHighlights(pressed);
        toggleRow.AddChild(_highlightsCheck);

        _recordCheck = new CheckBox
        {
            Text = "Rec",
            TooltipText = "Record frames to %AppData%/SpireNetMod/recordings",
        };
        _recordCheck.Toggled += pressed => SpireNetRuntime.Instance.SetRecordFrames(pressed);
        toggleRow.AddChild(_recordCheck);

        _perfCheck = new CheckBox
        {
            Text = "Perf",
            TooltipText = "Log 5s PerfMonitor summary stats",
        };
        _perfCheck.Toggled += pressed => SpireNetRuntime.Instance.SetPerfMonitorEnabled(pressed);
        toggleRow.AddChild(_perfCheck);

        var modelRow = new HBoxContainer();
        modelRow.AddThemeConstantOverride("separation", 4);
        root.AddChild(modelRow);

        _modelSelect = new OptionButton
        {
            FitToLongestItem = false,
            ClipText = true,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _modelSelect.ItemSelected += OnModelSelected;
        modelRow.AddChild(_modelSelect);

        _reloadModelsBtn = new Button
        {
            Text = "↻",
            TooltipText = "Reload models/ folder",
            CustomMinimumSize = new Vector2(28, 0),
        };
        _reloadModelsBtn.Pressed += () => SpireNetRuntime.Instance.ReloadModels();
        modelRow.AddChild(_reloadModelsBtn);

        _metricsLabel = new Label
        {
            Text = "Win: --  |  Fight: --  |  -- ms",
        };
        _metricsLabel.AddThemeColorOverride("font_color", TextPrimary);
        _metricsLabel.AddThemeFontSizeOverride("font_size", 12);
        root.AddChild(_metricsLabel);

        var topBox = new VBoxContainer();
        topBox.AddThemeConstantOverride("separation", 2);
        root.AddChild(topBox);

        _topLabels = new Label[3];
        for (var i = 0; i < 3; i++)
        {
            var lbl = new Label
            {
                Text = $"{i + 1}. --",
                ClipText = true,
                TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            };
            lbl.AddThemeColorOverride("font_color", i == 0 ? TextPrimary : TextMuted);
            lbl.AddThemeFontSizeOverride("font_size", 11);
            topBox.AddChild(lbl);
            _topLabels[i] = lbl;
        }

        _statusLabel = new Label
        {
            Text = "Idle",
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
        };
        _statusLabel.AddThemeColorOverride("font_color", TextMuted);
        _statusLabel.AddThemeFontSizeOverride("font_size", 11);
        root.AddChild(_statusLabel);

        _coopToggleBtn = new Button
        {
            Text = "Co-op ▸",
            Flat = true,
            Alignment = HorizontalAlignment.Left,
        };
        _coopToggleBtn.AddThemeColorOverride("font_color", TextMuted);
        _coopToggleBtn.Pressed += ToggleCoopDrawer;
        root.AddChild(_coopToggleBtn);

        _coopDrawer = new VBoxContainer
        {
            Visible = false,
        };
        _coopDrawer.AddThemeConstantOverride("separation", 4);
        root.AddChild(_coopDrawer);

        _botCountSelect = new OptionButton
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _botCountSelect.AddItem("0 Bots");
        _botCountSelect.AddItem("1 Bot");
        _botCountSelect.AddItem("2 Bots");
        _botCountSelect.AddItem("3 Bots");
        _botCountSelect.ItemSelected += idx =>
        {
            if (!_syncingCoopUi)
            {
                SpireNetRuntime.Instance.SetCoopBotCount((int)idx);
            }
        };
        _coopDrawer.AddChild(_botCountSelect);

        _botCharRows = new HBoxContainer[VirtualBotIds.MaxBots];
        _botCharSelects = new OptionButton[VirtualBotIds.MaxBots];
        for (var i = 0; i < VirtualBotIds.MaxBots; i++)
        {
            var slot = i;
            var row = new HBoxContainer();
            row.AddThemeConstantOverride("separation", 6);
            var lbl = new Label
            {
                Text = $"Bot {i + 1}",
                CustomMinimumSize = new Vector2(44, 0),
            };
            lbl.AddThemeColorOverride("font_color", TextMuted);
            lbl.AddThemeFontSizeOverride("font_size", 11);
            row.AddChild(lbl);

            var sel = new OptionButton
            {
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            };
            foreach (var ch in VirtualBotIds.ValidCharacters)
            {
                sel.AddItem(ch);
            }
            sel.ItemSelected += idx =>
            {
                if (!_syncingCoopUi && idx >= 0 && idx < VirtualBotIds.ValidCharacters.Length)
                {
                    SpireNetRuntime.Instance.SetCoopBotCharacter(slot, VirtualBotIds.ValidCharacters[(int)idx]);
                }
            };
            row.AddChild(sel);
            _coopDrawer.AddChild(row);
            _botCharRows[i] = row;
            _botCharSelects[i] = sel;
        }

        _mapVoteSelect = new OptionButton
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _mapVoteSelect.AddItem("Map: Follow Host");
        _mapVoteSelect.AddItem("Map: Independent");
        _mapVoteSelect.ItemSelected += idx =>
        {
            if (!_syncingCoopUi)
            {
                SpireNetRuntime.Instance.SetMapVoteMode((MapVoteMode)idx);
            }
        };
        _coopDrawer.AddChild(_mapVoteSelect);

        _syncLobbyBtn = new Button
        {
            Text = "Sync Bots to Lobby",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _syncLobbyBtn.Pressed += () => SpireNetRuntime.Instance.SyncCoopBotsToLobby();
        _coopDrawer.AddChild(_syncLobbyBtn);

        _botStatusLabels = new Label[VirtualBotIds.MaxBots];
        for (var i = 0; i < VirtualBotIds.MaxBots; i++)
        {
            var statusLbl = new Label
            {
                Text = "",
                Visible = false,
                ClipText = true,
                TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            };
            statusLbl.AddThemeColorOverride("font_color", TextMuted);
            statusLbl.AddThemeFontSizeOverride("font_size", 10);
            _coopDrawer.AddChild(statusLbl);
            _botStatusLabels[i] = statusLbl;
        }

        _edgeTab = new Button
        {
            Text = "SpireNet (F9)",
            Visible = false,
            Position = new Vector2(Math.Max(16, vpSize.X - 130), 72),
        };
        _edgeTab.Pressed += ToggleVisibility;
        _layer.AddChild(_edgeTab);
    }

    private Button MakeModeButton(string label, SpireNetMode mode)
    {
        var btn = new Button
        {
            Text = label,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            ToggleMode = false,
        };
        btn.Pressed += () => SpireNetRuntime.Instance.SetMode(mode);
        return btn;
    }

    private void OnHeaderInput(InputEvent ev)
    {
        if (_panel == null || !GodotObject.IsInstanceValid(_panel))
        {
            return;
        }
        if (ev is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed)
            {
                _dragging = true;
                _dragOffset = _panel.GlobalPosition - mb.GlobalPosition;
            }
            else
            {
                _dragging = false;
            }
        }
        else if (ev is InputEventMouseMotion mm && _dragging)
        {
            _panel.GlobalPosition = mm.GlobalPosition + _dragOffset;
        }
    }

    private void OnProcessFrame()
    {
        var f8 = Input.IsKeyPressed(Key.F8);
        var f9 = Input.IsKeyPressed(Key.F9);
        bool f8Edge = f8 && !_f8Down;
        bool f9Edge = f9 && !_f9Down;
        _f8Down = f8;
        _f9Down = f9;
        if (f8Edge || f9Edge)
        {
            var focusOwner = _panel?.GetViewport()?.GuiGetFocusOwner();
            bool typing = focusOwner is LineEdit or TextEdit;
            if (!typing)
            {
                if (f8Edge)
                {
                    SpireNetRuntime.Instance.TogglePause();
                }
                if (f9Edge)
                {
                    ToggleVisibility();
                }
            }
        }

        if (_coopExpanded)
        {
            _coopPollTimer += _tree?.Root?.GetProcessDeltaTime() ?? 0.016;
            if (_coopPollTimer >= 0.4)
            {
                _coopPollTimer = 0;
                RefreshCoopDynamic();
            }
        }
    }

    private void ToggleCoopDrawer()
    {
        _coopExpanded = !_coopExpanded;
        if (_coopToggleBtn != null)
        {
            _coopToggleBtn.Text = _coopExpanded ? "Co-op ▾" : "Co-op ▸";
        }
        if (_coopDrawer != null)
        {
            _coopDrawer.Visible = _coopExpanded;
        }
        if (_coopExpanded)
        {
            RefreshCoopDynamic();
        }
    }

    private void RefreshCoopDynamic()
    {
        if (_syncLobbyBtn != null)
        {
            bool hostingLoad = VirtualBotLobbyBridge.IsHostingLoadLobby(out _, out _);
            bool hostingNew = VirtualBotLobbyBridge.IsHostingLobby(out _, out _);
            _syncLobbyBtn.Disabled = !(hostingNew || hostingLoad);
            _syncLobbyBtn.Text = hostingLoad ? "Rejoin Bots to Save" : "Sync Bots to Lobby";
        }

        var statuses = VirtualBotHost.Instance.GetSeatStatuses();
        for (var i = 0; i < _botStatusLabels.Length; i++)
        {
            if (i < statuses.Count)
            {
                var st = statuses[i];
                _botStatusLabels[i].Text = $"Seat {st.SlotIndex + 1} [{st.CharacterId}]: {st.Status}";
                _botStatusLabels[i].TooltipText = _botStatusLabels[i].Text;
                _botStatusLabels[i].Visible = true;
            }
            else
            {
                _botStatusLabels[i].Visible = false;
            }
        }
    }

    private void ToggleVisibility()
    {
        if (_panel == null || _edgeTab == null || !GodotObject.IsInstanceValid(_panel))
        {
            return;
        }
        var next = !_panel.Visible;
        _panel.Visible = next;
        _edgeTab.Visible = !next;
    }

    private void OnModelSelected(long index)
    {
        if (_syncingModelList || _modelSelect == null)
        {
            return;
        }
        var models = SpireNetRuntime.Instance.AvailableModels;
        if (index >= 0 && index < models.Count)
        {
            SpireNetRuntime.Instance.SelectModel(models[(int)index]);
        }
    }

    private void OnRuntimeChanged()
    {
        if (Interlocked.Exchange(ref _refreshScheduled, 1) != 0)
        {
            return;
        }
        _ = GameThread.InvokeAsync(() =>
        {
            Interlocked.Exchange(ref _refreshScheduled, 0);
            Refresh();
        });
    }

    private void Refresh()
    {
        if (_panel == null || !GodotObject.IsInstanceValid(_panel))
        {
            return;
        }

        var rt = SpireNetRuntime.Instance;
        if (_renderedMode != rt.Mode)
        {
            _renderedMode = rt.Mode;
            StyleModeButton(_btnOff, rt.Mode == SpireNetMode.Off);
            StyleModeButton(_btnAdvisor, rt.Mode == SpireNetMode.Advisor);
            StyleModeButton(_btnAuto, rt.Mode == SpireNetMode.AutoPlay);
        }

        if (_btnPause != null)
        {
            bool pauseDisabled = rt.Mode != SpireNetMode.AutoPlay;
            if (_btnPause.Disabled != pauseDisabled)
            {
                _btnPause.Disabled = pauseDisabled;
            }
            string pauseText = rt.IsPaused ? "Resume (F8)" : "Pause (F8)";
            if (!string.Equals(_btnPause.Text, pauseText, StringComparison.Ordinal))
            {
                _btnPause.Text = pauseText;
            }
        }

        if (_turboCheck != null && _turboCheck.ButtonPressed != rt.TurboEnabled)
        {
            _turboCheck.SetPressedNoSignal(rt.TurboEnabled);
        }

        if (_highlightsCheck != null && _highlightsCheck.ButtonPressed != rt.ShowHighlights)
        {
            _highlightsCheck.SetPressedNoSignal(rt.ShowHighlights);
        }

        if (_recordCheck != null && _recordCheck.ButtonPressed != rt.RecordFrames)
        {
            _recordCheck.SetPressedNoSignal(rt.RecordFrames);
        }

        if (_perfCheck != null && _perfCheck.ButtonPressed != rt.PerfMonitorEnabled)
        {
            _perfCheck.SetPressedNoSignal(rt.PerfMonitorEnabled);
        }

        if (_modelSelect != null)
        {
            var models = rt.AvailableModels;
            bool changed = models.Count != _renderedModels.Length;
            if (!changed)
            {
                for (var i = 0; i < models.Count; i++)
                {
                    if (!string.Equals(models[i], _renderedModels[i], StringComparison.OrdinalIgnoreCase))
                    {
                        changed = true;
                        break;
                    }
                }
            }
            bool activeChanged = !string.Equals(_renderedActiveManifest, rt.ActiveManifestPath, StringComparison.OrdinalIgnoreCase);
            if (changed || activeChanged)
            {
                _syncingModelList = true;
                try
                {
                    if (changed)
                    {
                        _modelSelect.Clear();
                        if (models.Count == 0)
                        {
                            _modelSelect.AddItem("(No models in models/)");
                            _modelSelect.SetItemDisabled(0, true);
                            _modelSelect.Select(0);
                        }
                        else
                        {
                            foreach (var m in models)
                            {
                                var label = Path.GetFileName(m).Replace(".manifest.json", "", StringComparison.OrdinalIgnoreCase);
                                _modelSelect.AddItem(label);
                            }
                        }
                        var copy = new string[models.Count];
                        for (var i = 0; i < models.Count; i++)
                        {
                            copy[i] = models[i];
                        }
                        _renderedModels = copy;
                    }
                    _renderedActiveManifest = rt.ActiveManifestPath;
                    for (var i = 0; i < models.Count; i++)
                    {
                        if (string.Equals(models[i], rt.ActiveManifestPath, StringComparison.OrdinalIgnoreCase))
                        {
                            _modelSelect.Select(i);
                            break;
                        }
                    }
                }
                finally
                {
                    _syncingModelList = false;
                }
            }
        }

        var res = rt.LastResult;
        if (_metricsLabel != null)
        {
            if (res != null)
            {
                _metricsLabel.Text = $"Win: {res.PWin * 100f:0.0}%  |  Fight: {res.FightWinProb * 100f:0.0}%  |  {res.LatencyMs:0} ms";
            }
            else
            {
                _metricsLabel.Text = "Win: --  |  Fight: --  |  -- ms";
            }
        }

        var bindings = rt.LastBindings;
        for (var i = 0; i < _topLabels.Length; i++)
        {
            if (res != null && i < res.TopK.Length)
            {
                var c = res.TopK[i];
                var name = c.ActionIndex >= 0 && c.ActionIndex < bindings.Count
                    ? bindings[c.ActionIndex].Label
                    : $"action_{c.ActionIndex}";
                _topLabels[i].Text = $"{i + 1}. {name} ({c.Probability * 100f:0.0}%)";
                _topLabels[i].TooltipText = _topLabels[i].Text;
            }
            else
            {
                _topLabels[i].Text = $"{i + 1}. --";
                _topLabels[i].TooltipText = "";
            }
        }

        if (_statusLabel != null)
        {
            _statusLabel.Text = rt.RecordFrames
                ? $"[REC {rt.RecordedFrames}] {rt.StatusText}"
                : rt.StatusText;
            _statusLabel.TooltipText = rt.LastError ?? rt.StatusText;
        }

        bool coopChanged = _renderedCoopCount != rt.CoopBotCount || _renderedMapVote != rt.MapVoteMode;
        string[]? chars = null;
        if (!coopChanged)
        {
            chars = rt.CoopBotCharacters;
            if (chars.Length != _renderedCoopChars.Length)
            {
                coopChanged = true;
            }
            else
            {
                for (var i = 0; i < chars.Length; i++)
                {
                    if (!string.Equals(chars[i], _renderedCoopChars[i], StringComparison.OrdinalIgnoreCase))
                    {
                        coopChanged = true;
                        break;
                    }
                }
            }
        }
        if (coopChanged)
        {
            chars ??= rt.CoopBotCharacters;
            _renderedCoopCount = rt.CoopBotCount;
            _renderedMapVote = rt.MapVoteMode;
            _renderedCoopChars = chars;
            _syncingCoopUi = true;
            try
            {
                if (_botCountSelect != null)
                {
                    _botCountSelect.Select(Math.Clamp(rt.CoopBotCount, 0, VirtualBotIds.MaxBots));
                }
                for (var i = 0; i < _botCharRows.Length; i++)
                {
                    _botCharRows[i].Visible = i < rt.CoopBotCount;
                    if (i < chars.Length)
                    {
                        var charIdx = Array.FindIndex(
                            VirtualBotIds.ValidCharacters,
                            c => string.Equals(c, chars[i], StringComparison.OrdinalIgnoreCase));
                        if (charIdx >= 0)
                        {
                            _botCharSelects[i].Select(charIdx);
                        }
                    }
                }
                if (_mapVoteSelect != null)
                {
                    _mapVoteSelect.Select((int)rt.MapVoteMode);
                }
            }
            finally
            {
                _syncingCoopUi = false;
            }
        }
        if (_coopExpanded)
        {
            RefreshCoopDynamic();
        }
    }

    private void StyleModeButton(Button? btn, bool active)
    {
        if (btn == null)
        {
            return;
        }
        btn.AddThemeColorOverride("font_color", active ? Colors.White : TextMuted);
        var box = active ? _modeActiveBox : _modeInactiveBox;
        if (box != null)
        {
            btn.AddThemeStyleboxOverride("normal", box);
        }
    }

    private static StyleBoxFlat MakeBox(Color bg, Color border, int borderWidth, int radius, int margin)
    {
        var box = new StyleBoxFlat
        {
            BgColor = bg,
            BorderColor = border,
            BorderWidthLeft = borderWidth,
            BorderWidthRight = borderWidth,
            BorderWidthTop = borderWidth,
            BorderWidthBottom = borderWidth,
            CornerRadiusTopLeft = radius,
            CornerRadiusTopRight = radius,
            CornerRadiusBottomLeft = radius,
            CornerRadiusBottomRight = radius,
            ContentMarginLeft = margin,
            ContentMarginRight = margin,
            ContentMarginTop = margin,
            ContentMarginBottom = margin,
        };
        return box;
    }

    private void TearDown()
    {
        if (_tree != null)
        {
            _tree.ProcessFrame -= OnProcessFrame;
            _tree = null;
        }
        if (_layer != null && GodotObject.IsInstanceValid(_layer))
        {
            _layer.QueueFree();
        }
        _layer = null;
        _panel = null;
        _edgeTab = null;
    }
}
