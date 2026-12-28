package io.github.davidalexcode.eventsift;

import android.content.ContentValues;
import android.content.Context;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/** 配对信息、勾选的应用和还没送到的通知，都在应用私有目录里，不参与备份。 */
final class Store extends SQLiteOpenHelper {
    static final int MAX_ITEMS = 200;
    static final long MAX_AGE = 2 * 3600_000L;

    static final class Item {
        long n, at;
        String app, title, text;
    }

    private final SharedPreferences prefs;

    Store(Context c) {
        super(c, "queue.db", null, 1);
        prefs = c.getSharedPreferences("eventsift", Context.MODE_PRIVATE);
    }

    @Override
    public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE queue (n INTEGER PRIMARY KEY, at INTEGER, app TEXT, title TEXT, text TEXT)");
    }

    @Override
    public void onUpgrade(SQLiteDatabase db, int from, int to) {}

    // -- 配对 --
    byte[] id() {
        String s = prefs.getString("id", null);
        if (s == null) {
            s = Base64.getEncoder().encodeToString(Wire.random(16));
            prefs.edit().putString("id", s).commit();
        }
        return Base64.getDecoder().decode(s);
    }

    /** 没配对时返回 null。 */
    byte[] key() {
        String s = prefs.getString("key", null);
        return s == null ? null : Base64.getDecoder().decode(s);
    }

    String host() {
        return prefs.getString("host", "");
    }

    String computer() {
        return prefs.getString("computer", "");
    }

    void setHost(String host) {
        prefs.edit().putString("host", host).commit();
    }

    void paired(String host, String computer, byte[] key) {
        prefs.edit().putString("host", host).putString("computer", computer).putString("key", Base64.getEncoder().encodeToString(key)).commit();
    }

    void unpair() {
        prefs.edit().remove("key").remove("computer").commit();
        getWritableDatabase().delete("queue", null, null);
    }

    // -- 应用，默认一个都不选 --
    Set<String> chosen() {
        return new HashSet<>(prefs.getStringSet("apps", new HashSet<>()));
    }

    void choose(String pkg, boolean on) {
        Set<String> apps = chosen();
        if (on) apps.add(pkg);
        else apps.remove(pkg);
        prefs.edit().putStringSet("apps", apps).apply();
    }

    // -- 等着发的通知 --
    void add(long at, String app, String title, String text) {
        long n = prefs.getLong("n", 0) + 1;
        prefs.edit().putLong("n", n).commit(); // 编号先存盘再用，绝不重复
        ContentValues v = new ContentValues();
        v.put("n", n);
        v.put("at", at);
        v.put("app", app);
        v.put("title", title);
        v.put("text", text);
        getWritableDatabase().insertOrThrow("queue", null, v);
        trim();
    }

    /** 太旧的和超出数量的丢掉，留新的。 */
    void trim() {
        SQLiteDatabase db = getWritableDatabase();
        db.delete("queue", "at < ?", new String[] {String.valueOf(System.currentTimeMillis() - MAX_AGE)});
        db.execSQL("DELETE FROM queue WHERE n NOT IN (SELECT n FROM queue ORDER BY n DESC LIMIT " + MAX_ITEMS + ")");
    }

    int waiting() {
        try (Cursor c = getReadableDatabase().rawQuery("SELECT count(*) FROM queue", null)) {
            c.moveToFirst();
            return c.getInt(0);
        }
    }

    List<Item> first(int count) {
        List<Item> out = new ArrayList<>();
        try (Cursor c = getReadableDatabase().rawQuery("SELECT n, at, app, title, text FROM queue ORDER BY n LIMIT " + count, null)) {
            while (c.moveToNext()) {
                Item i = new Item();
                i.n = c.getLong(0);
                i.at = c.getLong(1);
                i.app = c.getString(2);
                i.title = c.getString(3);
                i.text = c.getString(4);
                out.add(i);
            }
        }
        return out;
    }

    void delivered(long n) {
        getWritableDatabase().delete("queue", "n <= ?", new String[] {String.valueOf(n)});
    }
}
