package io.github.davidalexcode.eventsift;

import android.content.Context;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.net.NetworkRequest;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.Log;
import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.util.Base64;
import java.util.List;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** 一个后台线程，按顺序把通知送到电脑。没送到的留着，过一会儿或连上 Wi-Fi 时再试。 */
final class Sender {
    enum State { IDLE, OK, OFFLINE, UNKNOWN }

    interface Paired {
        void done(String error);
    }

    private static final int BATCH = 20;
    private static final long[] WAITS = {3_000, 15_000, 60_000, 120_000};
    private static Sender one;

    static synchronized Sender get(Context c) {
        if (one == null) one = new Sender(c.getApplicationContext());
        return one;
    }

    final Store store;
    volatile State state = State.IDLE;
    volatile int waiting;
    private volatile Runnable watcher;
    private volatile Network wifi;
    private final Handler work, ui = new Handler(Looper.getMainLooper());
    private final Runnable flush = this::flush;
    private int fails;
    private long failedAt;

    private Sender(Context c) {
        store = new Store(c);
        HandlerThread t = new HandlerThread("sender");
        t.start();
        work = new Handler(t.getLooper());
        NetworkRequest want = new NetworkRequest.Builder().addTransportType(NetworkCapabilities.TRANSPORT_WIFI).build();
        c.getSystemService(ConnectivityManager.class).registerNetworkCallback(want, new ConnectivityManager.NetworkCallback() {
            @Override
            public void onAvailable(Network n) {
                wifi = n;
                now();
            }

            @Override
            public void onLost(Network n) {
                if (n.equals(wifi)) wifi = null;
            }
        });
    }

    /** 界面打开时传进来，状态一变就在主线程调用。 */
    void watch(Runnable r) {
        watcher = r;
    }

    void add(long at, String app, String title, String text) {
        work.post(() -> {
            if (store.key() == null) return;
            store.add(at, app, title, text);
            changed(state);
            if (fails == 0 || System.currentTimeMillis() - failedAt > WAITS[1]) flush();
        });
    }

    /** 不等了，马上试一次。没有要发的也会问一声电脑在不在。 */
    void now() {
        work.post(() -> {
            fails = 0;
            flush();
        });
    }

    void moveTo(String host) {
        work.post(() -> store.setHost(host));
        now();
    }

    void unpair() {
        work.post(() -> {
            work.removeCallbacks(flush);
            store.unpair();
            changed(State.IDLE);
        });
    }

    void pair(String host, String code, Paired then) {
        work.post(() -> {
            String error = null;
            try {
                byte[] salt = Wire.random(16), key = Wire.random(32), secret = Wire.codeSecret(code, salt);
                StringBuilder id = new StringBuilder();
                for (byte b : store.id()) id.append(String.format("%02x", b));
                JSONObject ask = new JSONObject().put("id", id.toString()).put("name", Build.MODEL).put("key", Base64.getEncoder().encodeToString(key));
                JSONObject got = ask(host, Wire.PAIR, salt, secret, ask);
                store.paired(host, got.getString("name"), key);
                fails = 0;
                changed(State.OK);
            } catch (Wire.Refused e) {
                error = e.code == Wire.WRONG_CODE ? "配对码不对" : "配对码已失效，在电脑上重新生成";
            } catch (IOException e) {
                error = "连不上电脑";
            } catch (GeneralSecurityException | JSONException | RuntimeException e) {
                error = "配对失败";
            }
            String result = error;
            ui.post(() -> then.done(result));
        });
    }

    private void flush() {
        work.removeCallbacks(flush);
        byte[] key = store.key();
        if (key == null) return;
        try {
            List<Store.Item> items;
            do {
                store.trim();
                items = store.first(BATCH);
                JSONArray list = new JSONArray();
                for (Store.Item i : items) {
                    double age = Math.max(0, System.currentTimeMillis() - i.at) / 1000.0;
                    list.put(new JSONObject().put("n", i.n).put("age", age).put("app", i.app).put("title", i.title).put("text", i.text));
                }
                store.delivered(ask(store.host(), Wire.EVENTS, store.id(), key, new JSONObject().put("items", list)).getLong("got"));
            } while (items.size() == BATCH);
            fails = 0;
            changed(State.OK);
        } catch (IOException | GeneralSecurityException | JSONException | RuntimeException e) {
            failedAt = System.currentTimeMillis();
            Log.w("eventsift", "没送到：" + e); // 只有出错原因，没有通知内容
            changed(e instanceof Wire.Refused ? State.UNKNOWN : State.OFFLINE);
            if (waiting > 0) work.postDelayed(flush, WAITS[Math.min(fails, WAITS.length - 1)]);
            fails++;
        }
    }

    private JSONObject ask(String host, byte kind, byte[] id, byte[] secret, JSONObject data) throws IOException, GeneralSecurityException, JSONException {
        InetSocketAddress to = Wire.address(host);
        Network n = wifi; // Wi-Fi 不能上网时系统会改走流量，要指定走 Wi-Fi；手机自己开热点时没有它
        InetAddress ip = n == null ? InetAddress.getByName(to.getHostString()) : n.getByName(to.getHostString());
        try (Socket s = new Socket()) {
            if (n != null) n.bindSocket(s);
            s.connect(new InetSocketAddress(ip, to.getPort()), 4000);
            s.setSoTimeout(8000);
            byte[] answer = Wire.ask(s, kind, id, secret, data.toString().getBytes(StandardCharsets.UTF_8));
            return new JSONObject(new String(answer, StandardCharsets.UTF_8));
        }
    }

    private void changed(State s) {
        state = s;
        waiting = store.waiting();
        Runnable r = watcher;
        if (r != null) ui.post(r);
    }
}
