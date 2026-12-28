package io.github.davidalexcode.eventsift;

import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Base64;

/** 用应用里的 Wire 向真的电脑端配对、发通知、重发。由 tests/test_phone_java.py 编译运行。 */
public final class WireCheck {
    private static String host;

    public static void main(String[] a) throws Exception {
        host = a[0];
        byte[] id = Wire.random(16), key = Wire.random(32);
        StringBuilder hex = new StringBuilder();
        for (byte b : id) hex.append(String.format("%02x", b));
        String me = "{\"id\":\"" + hex + "\",\"name\":\"Java\",\"key\":\"" + Base64.getEncoder().encodeToString(key) + "\"}";
        try {
            pair("AAAA-AAAA-AAAA", me);
        } catch (Wire.Refused e) {
            System.out.println("wrong " + e.code);
        }
        System.out.println("pair " + pair(a[1].toLowerCase(), me).contains("name"));
        String items = "{\"items\":[{\"n\":1,\"age\":1.5,\"app\":\"微信\",\"title\":\"项目群\",\"text\":\"张三: 服务器挂了\"}]}";
        System.out.println(ask(Wire.EVENTS, id, key, items));
        System.out.println(ask(Wire.EVENTS, id, key, items));
        try {
            ask(Wire.EVENTS, id, Wire.random(32), items);
        } catch (Wire.Refused e) {
            System.out.println("unknown " + e.code);
        }
    }

    private static String pair(String code, String me) throws Exception {
        byte[] salt = Wire.random(16);
        return ask(Wire.PAIR, salt, Wire.codeSecret(code, salt), me);
    }

    private static String ask(byte kind, byte[] id, byte[] secret, String data) throws Exception {
        java.net.InetSocketAddress to = Wire.address(host);
        try (Socket s = new Socket(to.getHostString(), to.getPort())) {
            s.setSoTimeout(5000);
            return new String(Wire.ask(s, kind, id, secret, data.getBytes(StandardCharsets.UTF_8)), StandardCharsets.UTF_8);
        }
    }
}
