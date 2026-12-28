package io.github.davidalexcode.eventsift;

import android.app.Notification;
import android.content.ComponentName;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.Parcelable;
import android.service.notification.NotificationListenerService;
import android.service.notification.StatusBarNotification;
import java.util.LinkedHashMap;
import java.util.Map;

/** 系统每来一条通知就叫一次。没勾选的应用在这里就丢掉，不存也不发。 */
public final class Listener extends NotificationListenerService {
    private static final int MAX_TITLE = 200, MAX_TEXT = 500;

    /** 应用常会原样刷新同一条通知，记住上次的内容，没变就不再发。 */
    private final Map<String, String> shown = new LinkedHashMap<>() {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, String> e) {
            return size() > 200;
        }
    };

    @Override
    public void onCreate() {
        super.onCreate();
        Sender.get(this).now();
    }

    @Override
    public void onListenerDisconnected() {
        requestRebind(new ComponentName(this, Listener.class));
    }

    @Override
    public void onNotificationRemoved(StatusBarNotification s) {
        if (s != null) shown.remove(s.getKey());
    }

    @Override
    public void onNotificationPosted(StatusBarNotification s) {
        if (s == null || s.getPackageName().equals(getPackageName()) || !Sender.get(this).store.chosen().contains(s.getPackageName())) return;
        Notification n = s.getNotification();
        // 常驻的是音乐、下载进度这类；分组摘要的内容和里面的单条重复
        if (s.isOngoing() || (n.flags & Notification.FLAG_GROUP_SUMMARY) != 0) return;
        String[] said = read(n.extras);
        if (said[0].isEmpty() && said[1].isEmpty()) return;
        String all = said[0] + '\n' + said[1];
        if (all.equals(shown.put(s.getKey(), all))) return;
        Sender.get(this).add(s.getPostTime(), name(s.getPackageName()), said[0], said[1]);
    }

    /** 标题和正文。聊天类通知取最后一句，写成“谁: 说了什么”。 */
    private static String[] read(Bundle x) {
        String title = text(x, Notification.EXTRA_TITLE), body = text(x, Notification.EXTRA_BIG_TEXT);
        if (body.isEmpty()) body = text(x, Notification.EXTRA_TEXT);
        Parcelable[] messages = x.getParcelableArray(Notification.EXTRA_MESSAGES);
        if (messages != null && messages.length > 0 && messages[messages.length - 1] instanceof Bundle) {
            Bundle last = (Bundle) messages[messages.length - 1];
            String group = text(x, Notification.EXTRA_CONVERSATION_TITLE), who = text(last, "sender"), said = text(last, "text");
            if (!group.isEmpty()) title = group;
            if (!said.isEmpty()) body = who.isEmpty() || who.equals(title) ? said : who + ": " + said;
        }
        return new String[] {cut(title, MAX_TITLE), cut(body, MAX_TEXT)};
    }

    private static String text(Bundle b, String key) {
        CharSequence s = b.getCharSequence(key);
        return s == null ? "" : s.toString().trim();
    }

    private static String cut(String s, int max) {
        return s.length() <= max ? s : s.substring(0, max - 1) + "…";
    }

    private String name(String pkg) {
        PackageManager pm = getPackageManager();
        try {
            return pm.getApplicationLabel(pm.getApplicationInfo(pkg, 0)).toString();
        } catch (PackageManager.NameNotFoundException e) {
            return pkg;
        }
    }
}
