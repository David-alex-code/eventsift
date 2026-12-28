package io.github.davidalexcode.eventsift;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ComponentName;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.os.Build;
import android.os.Bundle;
import android.os.PowerManager;
import android.provider.Settings;
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.Switch;
import android.widget.TextView;
import java.text.Collator;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** 唯一的界面：上面是电脑，下面是要转发的应用。 */
public final class MainActivity extends Activity {
    private static final class App {
        String pkg, name;
        ResolveInfo info;
        Drawable icon;
    }

    private Sender sender;
    private final List<App> all = new ArrayList<>(), apps = new ArrayList<>();
    private final BaseAdapter list = new Apps();
    private LinearLayout setup, computer;
    private TextView access, battery, name, status, trouble;
    private EditText host, code, search;
    private Button pair;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        sender = Sender.get(this);
        ListView v = new ListView(this);
        v.setDivider(null);
        v.setSelector(android.R.color.transparent);
        v.setClipToPadding(false);
        v.setPadding(dp(16), dp(20), dp(16), dp(24));
        v.setScrollBarStyle(View.SCROLLBARS_OUTSIDE_OVERLAY);
        v.setItemsCanFocus(true);
        v.addHeaderView(header(), null, false);
        v.setAdapter(list);
        setContentView(v);
        if (Build.VERSION.SDK_INT >= 27 && getResources().getBoolean(R.bool.light)) { // 更旧的系统只有白色按键，保持黑底
            getWindow().setNavigationBarColor(getColor(R.color.bg));
            v.setSystemUiVisibility(v.getSystemUiVisibility() | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR);
        }
        loadApps();
    }

    @Override
    protected void onResume() {
        super.onResume();
        sender.watch(this::refresh);
        sender.now();
        refresh();
    }

    @Override
    protected void onPause() {
        sender.watch(null);
        super.onPause();
    }

    // -- 上半部分 --
    private View header() {
        LinearLayout h = column();

        access = row("打开通知权限", v -> openAccess());
        h.addView(access, gap(12));

        setup = column();
        setup.setBackgroundResource(R.drawable.card);
        setup.setPadding(dp(16), dp(16), dp(16), dp(16));
        host = field("电脑地址", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        host.setText(sender.store.host());
        code = field("配对码", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        trouble = label("", 14, R.color.hot);
        trouble.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        trouble.setVisibility(View.GONE);
        pair = new Button(this);
        pair.setText("配对");
        pair.setTextColor(getColor(R.color.bg));
        pair.setBackgroundResource(R.drawable.pill);
        pair.setStateListAnimator(null);
        pair.setOnClickListener(v -> startPairing());
        setup.addView(host, gap(10));
        setup.addView(code, gap(10));
        setup.addView(trouble, gap(10));
        setup.addView(pair, new LinearLayout.LayoutParams(-1, dp(48)));
        h.addView(setup, gap(12));

        computer = column();
        computer.setBackgroundResource(R.drawable.tap);
        computer.setPadding(dp(16), dp(14), dp(16), dp(14));
        computer.setOnClickListener(v -> openComputer());
        name = label("", 17, R.color.ink);
        name.setTypeface(Typeface.DEFAULT_BOLD);
        status = label("", 14, R.color.soft);
        computer.addView(name);
        computer.addView(status);
        h.addView(computer, gap(12));

        battery = row("允许后台运行", v -> open(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)));
        h.addView(battery, gap(12));

        TextView t = label("转发这些应用", 14, R.color.soft);
        t.setPadding(dp(4), dp(12), 0, 0);
        h.addView(t, gap(8));
        search = field("搜索", InputType.TYPE_CLASS_TEXT);
        search.addTextChangedListener(new TextWatcher() {
            @Override
            public void beforeTextChanged(CharSequence s, int a, int b, int c) {}

            @Override
            public void onTextChanged(CharSequence s, int a, int b, int c) {}

            @Override
            public void afterTextChanged(Editable s) {
                filter();
            }
        });
        h.addView(search, gap(6));
        return h;
    }

    private void refresh() {
        boolean paired = sender.store.key() != null;
        access.setVisibility(allowed() ? View.GONE : View.VISIBLE);
        setup.setVisibility(paired ? View.GONE : View.VISIBLE);
        computer.setVisibility(paired ? View.VISIBLE : View.GONE);
        battery.setVisibility(paired && !getSystemService(PowerManager.class).isIgnoringBatteryOptimizations(getPackageName()) ? View.VISIBLE : View.GONE);
        name.setText(sender.store.computer());
        String kept = sender.waiting > 0 ? "，" + sender.waiting + " 条待发" : "";
        switch (sender.state) {
            case OK: status.setText("已连接"); break;
            case OFFLINE: status.setText("连不上电脑" + kept); break;
            case UNKNOWN: status.setText("电脑不认识这台手机，需要重新配对"); break;
            default: status.setText("正在连接"); break;
        }
        status.setTextColor(getColor(sender.state == Sender.State.UNKNOWN ? R.color.hot : R.color.soft));
    }

    private void startPairing() {
        String at = host.getText().toString().trim(), typed = code.getText().toString();
        try {
            Wire.address(at);
        } catch (IllegalArgumentException e) {
            say("电脑地址不对");
            return;
        }
        if (Wire.tidy(typed).length() != Wire.CODE_LENGTH) {
            say("配对码是 12 位");
            return;
        }
        say(null);
        pair.setEnabled(false);
        pair.setText("正在配对");
        sender.pair(at, typed, error -> {
            pair.setEnabled(true);
            pair.setText("配对");
            say(error);
            if (error == null) code.setText("");
            refresh();
        });
    }

    private void say(String error) {
        trouble.setText(error);
        trouble.setVisibility(error == null ? View.GONE : View.VISIBLE);
    }

    private void openComputer() {
        EditText at = field("电脑地址", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        at.setText(sender.store.host());
        LinearLayout box = column();
        box.setPadding(dp(20), dp(16), dp(20), 0);
        box.addView(at);
        new AlertDialog.Builder(this)
                .setTitle(sender.store.computer())
                .setView(box)
                .setPositiveButton("保存", (d, w) -> {
                    try {
                        Wire.address(at.getText().toString());
                        sender.moveTo(at.getText().toString().trim());
                    } catch (IllegalArgumentException e) {
                        status.setText("电脑地址不对，没有改");
                    }
                })
                .setNeutralButton("发送测试", (d, w) -> {
                    sender.add(System.currentTimeMillis(), "eventsift", "测试", "手机通知已接通 " + System.currentTimeMillis() % 100000);
                    sender.now();
                })
                .setNegativeButton("取消配对", (d, w) -> sender.unpair())
                .show();
    }

    private boolean allowed() {
        String on = Settings.Secure.getString(getContentResolver(), "enabled_notification_listeners");
        if (on != null) for (String s : on.split(":")) {
            ComponentName c = ComponentName.unflattenFromString(s);
            if (c != null && c.getPackageName().equals(getPackageName())) return true;
        }
        return false;
    }

    private void openAccess() {
        if (Build.VERSION.SDK_INT >= 30) {
            Intent mine = new Intent(Settings.ACTION_NOTIFICATION_LISTENER_DETAIL_SETTINGS)
                    .putExtra(Settings.EXTRA_NOTIFICATION_LISTENER_COMPONENT_NAME, new ComponentName(this, Listener.class).flattenToString());
            if (open(mine)) return;
        }
        open(new Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS));
    }

    private boolean open(Intent i) {
        try {
            startActivity(i);
            return true;
        } catch (RuntimeException e) { // 有的系统没有这个页面
            return false;
        }
    }

    // -- 应用列表 --
    private void loadApps() {
        new Thread(() -> {
            PackageManager pm = getPackageManager();
            Map<String, App> found = new HashMap<>();
            for (ResolveInfo r : pm.queryIntentActivities(new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER), 0)) {
                App a = new App();
                a.pkg = r.activityInfo.packageName;
                a.name = r.activityInfo.applicationInfo.loadLabel(pm).toString();
                a.info = r;
                if (!a.pkg.equals(getPackageName())) found.putIfAbsent(a.pkg, a);
            }
            Set<String> chosen = sender.store.chosen();
            Collator zh = Collator.getInstance(Locale.CHINA);
            List<App> sorted = new ArrayList<>(found.values());
            sorted.sort((a, b) -> chosen.contains(a.pkg) != chosen.contains(b.pkg) ? (chosen.contains(a.pkg) ? -1 : 1) : zh.compare(a.name, b.name));
            runOnUiThread(() -> {
                all.clear();
                all.addAll(sorted);
                filter();
            });
        }).start();
    }

    private void filter() {
        String want = search.getText().toString().trim().toLowerCase(Locale.ROOT);
        apps.clear();
        for (App a : all) if (a.name.toLowerCase(Locale.ROOT).contains(want)) apps.add(a);
        list.notifyDataSetChanged();
    }

    private final class Apps extends BaseAdapter {
        @Override
        public int getCount() {
            return apps.size();
        }

        @Override
        public Object getItem(int i) {
            return apps.get(i);
        }

        @Override
        public long getItemId(int i) {
            return i;
        }

        @Override
        public View getView(int i, View old, ViewGroup parent) {
            LinearLayout row = (LinearLayout) old;
            if (row == null) {
                row = new LinearLayout(MainActivity.this);
                row.setGravity(Gravity.CENTER_VERTICAL);
                row.setMinimumHeight(dp(60));
                row.setPadding(dp(4), 0, dp(4), 0);
                row.addView(new ImageView(MainActivity.this), new LinearLayout.LayoutParams(dp(36), dp(36)));
                Switch s = new Switch(MainActivity.this);
                s.setTextSize(16);
                s.setTextColor(getColor(R.color.ink));
                s.setSingleLine();
                s.setEllipsize(TextUtils.TruncateAt.END);
                s.setPadding(dp(14), 0, 0, 0);
                row.addView(s, new LinearLayout.LayoutParams(-1, dp(60)));
            }
            App a = apps.get(i);
            if (a.icon == null) a.icon = a.info.loadIcon(getPackageManager());
            ((ImageView) row.getChildAt(0)).setImageDrawable(a.icon);
            Switch s = (Switch) row.getChildAt(1);
            s.setOnCheckedChangeListener(null); // 行会被重复使用，先摘掉上一个应用的
            s.setText(a.name);
            s.setChecked(sender.store.chosen().contains(a.pkg));
            s.setOnCheckedChangeListener((b, on) -> sender.store.choose(a.pkg, on));
            return row;
        }
    }

    // -- 小零件 --
    private LinearLayout column() {
        LinearLayout v = new LinearLayout(this);
        v.setOrientation(LinearLayout.VERTICAL);
        return v;
    }

    private TextView label(String text, int size, int color) {
        TextView v = new TextView(this);
        v.setText(text);
        v.setTextSize(size);
        v.setTextColor(getColor(color));
        return v;
    }

    private TextView row(String text, View.OnClickListener then) {
        TextView v = label(text, 16, R.color.ink);
        v.setBackgroundResource(R.drawable.tap);
        v.setGravity(Gravity.CENTER_VERTICAL);
        v.setMinHeight(dp(56));
        v.setPadding(dp(16), 0, dp(16), 0);
        v.setOnClickListener(then);
        return v;
    }

    private EditText field(String hint, int type) {
        EditText v = new EditText(this);
        v.setHint(hint);
        v.setInputType(type);
        v.setTextSize(16);
        v.setSingleLine();
        v.setBackgroundResource(R.drawable.well);
        v.setPadding(dp(14), 0, dp(14), 0);
        v.setMinHeight(dp(48));
        return v;
    }

    private LinearLayout.LayoutParams gap(int below) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-1, -2);
        p.bottomMargin = dp(below);
        return p;
    }

    private int dp(int n) {
        return Math.round(n * getResources().getDisplayMetrics().density);
    }
}
